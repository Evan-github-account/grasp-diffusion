"""Continues the training with your own labelled frames.

    python finetune.py training/                               writes weights/finetuned.pt
    python predict.py scene.npz --weights weights/finetuned.pt

training/: one .npz per frame, as exported by Grasp Annotator:
    depth (h, w) [mm or m], K (3, 3), T (3, 4), area (4), pose (n, 7) = x, y, z of the TCP, yaw, lean x, lean y, width, good (n), optionally labels (h, w)

Every fifth frame is kept out of the training to compare the networks before and after. The old networks are taught along with the
labels, so that a few labels do not make them forget what they know.
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pick_filter.scene import CELL

from grasp_diffusion.model import SAMPLES, alpha_bar, decode, encode, item_points, judge_of, patches
from grasp_diffusion.predictor import WEIGHTS, GraspPredictor


class Labels:
    """Objects with their labelled grasps, from the training files."""

    def __init__(self, files, net):
        self.dev, self.items, self.skipped = net.net.dev, [], 0
        for frame, f in enumerate(files):
            z = np.load(f)
            d = z["depth"]
            d = d.astype(np.float32) / (1000 if d.dtype.kind in "ui" else 1)
            s = net.filter.scene(d, z["K"], z["T"], z["area"], z["labels"] if "labels" in z else None, removal=None)
            pose, good = z["pose"].reshape(-1, 7).astype(float), z["good"].astype(bool)
            _, own, _ = s.at(pose[:, :3])
            for n in np.flatnonzero(own < 0):                       # beside the object, for example at a handle: the nearest one within 2 cm
                j, i = np.nonzero(s.L >= 0)
                r = np.hypot(s.x0 + (i + .5) * CELL - pose[n, 0], s.y0 + (j + .5) * CELL - pose[n, 1])
                if len(r) and r.min() < .02:
                    own[n] = s.L[j[r.argmin()], i[r.argmin()]]
            H, L, hole = (torch.tensor(v, device=self.dev)[None] for v in (s.H, s.L.astype(np.int16), s.hole))
            ids, cen, pts = item_points(s.H, s.L, s.x0, s.y0, CELL, np.random.default_rng(0), hole=s.hole)
            for o, c, p in zip(ids, cen, pts):
                k = own == o
                if k.any():
                    self.items.append(dict(frame=frame, id=int(o), map=(H, L, s.x0, s.y0, hole), centre=self.t(c), points=self.t(p), pose=self.t(pose[k]), good=self.t(good[k])))
            self.skipped += int((~np.isin(own, ids)).sum())

    def t(self, a):
        return torch.tensor(np.asarray(a), dtype=torch.float32, device=self.dev)

    def count(self, frames=None):
        g = [i["good"] for i in self.items if frames is None or i["frame"] in frames]
        return (int(sum(v.sum() for v in g)), int(sum((1 - v).sum() for v in g))) if g else (0, 0)


def views(i, pose):
    """What the discriminator sees of grasps on one object."""
    H, L, x0, y0, hole = i["map"]
    return patches(H, L, torch.zeros(len(pose), dtype=torch.long, device=pose.device), torch.full((len(pose),), i["id"], device=pose.device), pose, x0, y0, CELL, hole)


def turned(p, g):
    """Points and grasps relative to the centre of the object, turned about the vertical and mirrored at random."""
    p, g, f = p.clone(), g.clone(), torch.rand(len(p), 1, device=p.device) * 2 * np.pi
    m = torch.where(torch.rand(len(p), 1, device=p.device) < .5, -1., 1.)
    c, s = torch.cos(f), torch.sin(f)
    for v, i in ((p, 0), (g, 0), (g, 4)):
        x, y = v[..., i].clone(), v[..., i + 1].clone()
        v[..., i], v[..., i + 1] = c * x - s * y * m, s * x + c * y * m
    g[..., 3] = g[..., 3] * m + f
    p[..., :3] += .015 * torch.randn_like(p[..., :3])
    p[..., 2] += .03 * torch.randn(len(p), 1, device=p.device)
    return p, encode(g, torch.zeros(2, device=p.device))


def close(a, b):
    """Whether grasps a (n, 7) and b (m, 7) are nearly the same: within 2 cm, 20 deg of yaw and 15 deg of lean."""
    yaw = (a[:, None, 3] - b[None, :, 3] + np.pi / 2) % np.pi - np.pi / 2
    return ((a[:, None, :3] - b[None, :, :3]).norm(dim=-1) < .02) & (yaw.abs() < np.radians(20)) & ((a[:, None, 4:6] - b[None, :, 4:6]).norm(dim=-1) < np.radians(15))


def proposals(gen, items, n, seed):
    """n grasps of the generator for each object (objects, n, 7)."""
    p = torch.stack([i["points"] for i in items])
    return decode(gen.sample(p, n, rng=torch.Generator(p.device).manual_seed(seed)), torch.stack([i["centre"] for i in items])[:, None])


class Bag:
    """Different numbers of grasps per object, all on the device, for drawing many at once."""

    def __init__(self, grasps, items):
        n = [len(g) for g in grasps]
        self.g = torch.cat([g - F.pad(i["centre"], (0, 5)) for g, i in zip(grasps, items)])                 # relative to the centre of the object
        self.points = torch.stack([i["points"] for i in items])
        self.n, self.first = torch.tensor(n, device=self.g.device), torch.tensor(np.cumsum([0] + n[:-1]), device=self.g.device)

    def draw(self, objects, count):
        """Points of random objects, and `count` of the grasps of each one."""
        k = torch.randint(len(self.n), (objects,), device=self.g.device)
        return self.points[k], self.g[self.first[k][:, None] + (torch.rand(objects, count, device=self.g.device) * self.n[k][:, None]).long()]


def denoise(m, p, g):
    """Loss of the generator for points p (B, points, 5) and clean grasps g (B, n, 7)."""
    p, x = turned(p, g)
    t = torch.rand(len(p), device=p.device)
    A = alpha_bar(t)[:, None, None]
    y = A.sqrt() * x + (1 - A).sqrt() * torch.randn_like(x)
    return ((A / (1 - A)).clamp(.05, 5.) ** .5 * F.smooth_l1_loss(m(y, t, m.tokens(p)), x, reduction="none", beta=.5)).mean()


@torch.no_grad()
def rate(gen, dis, items):
    """Numbers on labelled objects: how well the scores separate good from bad, and how often good labels are proposed."""
    q, y, near, first = [], [], [], []
    drawn = [p for k in range(0, len(items), 64) for p in proposals(gen, items[k:k + 64], SAMPLES, k)]
    for i, p in zip(items, drawn):
        q.append(dis(*views(i, i["pose"]))), y.append(i["good"])
        g = i["pose"][i["good"] > 0]
        if len(g):
            near.append(close(p, g).any(0).float().mean().item())
            first.append(close(p[dis(*views(i, p)).argmax()][None], g).any().item())
    q, y = torch.cat(q), torch.cat(y) > 0
    order = ((q[y][:, None] > q[~y][None]).float().mean().item()) if y.any() and (~y).any() else float("nan")
    return dict(order=order, proposed=float(np.mean(near)) if near else float("nan"), first=float(np.mean(first)) if first else float("nan"))


def train(net, step, steps, lr, say):
    """AdamW with a moving average of the weights, which is what is returned. Mixed precision on a graphics card."""
    cuda = next(net.parameters()).is_cuda
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=.01, fused=cuda)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1)
    mean = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(max(0., min(.999, 1 - 10 / steps))))
    total = 0.
    for n in range(1, steps + 1):
        with torch.autocast("cuda", torch.float16, enabled=cuda):
            loss = step(net)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scaler.step(opt), scaler.update(), sch.step(), mean.update_parameters(net)
        total = total + loss.detach()                               # read only when it is printed: no waiting for the card in between
        if n % max(steps // 4, 1) == 0:
            say(f"  step {n} of {steps}, loss {total.item() / max(steps // 4, 1):.4f}")
            total = 0.
    return mean.module.eval()


def finetune(folder, weights=WEIGHTS, out=WEIGHTS.with_name("finetuned.pt"), steps=1500, keep=.5, device=None, seed=0, say=print):
    """keep: share of the training that repeats the old networks. Returns the numbers on the held-out frames before and after."""
    files = sorted(Path(folder).glob("*.npz"))
    if len(files) < 5:
        raise SystemExit(f"{folder}: {len(files)} training files, at least 5 are needed (50 or more are recommended)")
    torch.manual_seed(seed)
    rng, start = np.random.default_rng(seed), time.time()
    net = GraspPredictor(weights, device, removal=None)
    dev, w = net.net.dev, torch.load(weights, map_location="cpu", weights_only=True)
    D = Labels(files, net)
    test = set(rng.permutation(len(files))[:max(1, len(files) // 5)].tolist())
    fit, held = [i for i in D.items if i["frame"] not in test], [i for i in D.items if i["frame"] in test]
    say(f"{len(files)} frames, {len(test)} of them held out | training: %d good, %d bad" % D.count(set(range(len(files))) - test) + " | held out: %d good, %d bad" % D.count(test)
        + (f" | {D.skipped} grasps without an object left out" if D.skipped else ""))
    good, bad = D.count(set(range(len(files))) - test)
    if not good or not bad or not held:
        raise SystemExit("Good and bad grasps are needed, and labelled objects in the held-out frames too")
    gen, dis = net.net.gen, judge_of(w["discriminator"]).to(dev).eval()
    before = rate(gen, dis, held)

    # what the old networks do on the same objects
    with torch.no_grad():
        old = [p for k in range(0, len(fit), 64) for p in proposals(gen, fit[k:k + 64], 2 * SAMPLES, seed + 1 + k)]
        for i, p in zip(fit, old):
            i["old"] = p
            q = dis(*views(i, i["old"]))
            i["best"] = i["old"][q.argsort(descending=True)[:SAMPLES // 2]]
            i["x"] = [v for v in views(i, torch.cat([i["pose"], i["old"]]))]
            i["y"] = torch.cat([i["good"], torch.sigmoid(q)])
    n = [len(i["pose"]) for i in fit]
    X, E = torch.cat([i["x"][0][:k] for i, k in zip(fit, n)]), torch.cat([i["x"][1][:k] for i, k in zip(fit, n)])
    X0, E0 = torch.cat([i["x"][0][k:] for i, k in zip(fit, n)]), torch.cat([i["x"][1][k:] for i, k in zip(fit, n)])
    Y, Y0 = torch.cat([i["good"] for i in fit]), torch.cat([i["y"][k:] for i, k in zip(fit, n)])
    yes, no = torch.nonzero(Y > 0)[:, 0], torch.nonzero(Y == 0)[:, 0]

    def mirrored(x, e):
        if torch.rand(1) < .5:
            x, e = x.flip(2), e * torch.tensor([1, -1, 1, 1, 1.], device=dev)
        if torch.rand(1) < .5:
            x, e = x.flip(3), e * torch.tensor([1, 1, -1, 1, 1.], device=dev)
        return torch.cat([x[:, :1] + .02 * torch.randn_like(x[:, :1]) + .03 * torch.randn(len(x), 1, 1, 1, device=dev), x[:, 1:]], 1), e

    def judge_step(m):
        a = torch.cat([k[torch.randint(len(k), (64,), device=dev)] for k in (yes, no)])            # as many good as bad ones
        b = torch.randint(len(X0), (128,), device=dev)
        return (1 - keep) * F.binary_cross_entropy_with_logits(m(*mirrored(X[a], E[a])), Y[a]) + keep * F.binary_cross_entropy_with_logits(m(*mirrored(X0[b], E0[b])), Y0[b])
    say("scores")
    new_dis = train(copy.deepcopy(dis), judge_step, steps, 1e-4, say)                              # stays in eval mode: normalisation as before

    has = [i for i in fit if i["good"].any()]
    labelled, best = Bag([i["pose"][i["good"] > 0] for i in has], has), Bag([i["best"] for i in fit], fit)
    gen_step = lambda m: (1 - keep) * denoise(m, *labelled.draw(32, 8)) + keep * denoise(m, *best.draw(32, 16))
    say("grasps")
    new_gen = train(copy.deepcopy(gen), gen_step, steps, 1e-4, say)
    after = rate(new_gen, new_dis, held)
    cpu = lambda m: {k: v.detach().cpu() for k, v in m.state_dict().items()}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({**w, "generator": cpu(new_gen), "discriminator": cpu(new_dis)}, out)
    say(f"\nheld-out frames ({sum(len(i['pose']) for i in held)} labels)            before   after")
    for k, t in (("order", "good label scored above bad one"), ("proposed", "good labels that are proposed"), ("first", "highest score is a good label")):
        say(f"  {t:<36} {100 * before[k]:5.1f} %  {100 * after[k]:5.1f} %")
    say(f"\n{out}  ({time.time() - start:.0f} s on {dev})")
    if any(after[k] < before[k] - .005 for k in before):
        say("At least one number got worse: compare the grasps on your own frames before you use the new weights, or label more.")
    return before, after


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="training files")
    ap.add_argument("--weights", default=str(WEIGHTS), help="networks to start from")
    ap.add_argument("--out", default=str(WEIGHTS.with_name("finetuned.pt")))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--keep", type=float, default=.5, help="share of the training that repeats the old networks, 0 to 1")
    ap.add_argument("--device", choices=["cuda", "cpu"])
    a = ap.parse_args()
    if Path(a.out).resolve() == Path(a.weights).resolve():
        ap.error("--out would replace the weights the training starts from")
    finetune(a.folder, a.weights, Path(a.out), a.steps, a.keep, a.device)


if __name__ == "__main__":
    main()
