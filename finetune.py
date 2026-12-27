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
            H, L = torch.tensor(s.H, device=self.dev)[None], torch.tensor(s.L.astype(np.int64), device=self.dev)[None]
            ids, cen, pts = item_points(s.H, s.L, s.x0, s.y0, CELL, np.random.default_rng(0))
            for o, c, p in zip(ids, cen, pts):
                k = own == o
                if k.any():
                    self.items.append(dict(frame=frame, id=int(o), map=(H, L, s.x0, s.y0), centre=self.t(c), points=self.t(p), pose=self.t(pose[k]), good=self.t(good[k])))
            self.skipped += int((~np.isin(own, ids)).sum())

    def t(self, a):
        return torch.tensor(np.asarray(a), dtype=torch.float32, device=self.dev)

    def count(self, frames=None):
        g = [i["good"] for i in self.items if frames is None or i["frame"] in frames]
        return (int(sum(v.sum() for v in g)), int(sum((1 - v).sum() for v in g))) if g else (0, 0)


def views(i, pose):
    """What the discriminator sees of grasps on one object."""
    H, L, x0, y0 = i["map"]
    return patches(H, L, torch.zeros(len(pose), dtype=torch.long, device=pose.device), torch.full((len(pose),), i["id"], device=pose.device), pose, x0, y0, CELL)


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


@torch.no_grad()
def rate(gen, dis, items):
    """Numbers on labelled objects: how well the scores separate good from bad, and how often good labels are proposed."""
    q, y, near, first = [], [], [], []
    for i in items:
        q.append(dis(*views(i, i["pose"]))), y.append(i["good"])
        g = i["pose"][i["good"] > 0]
        if len(g):
            p = decode(gen.sample(i["points"][None], SAMPLES, rng=torch.Generator(g.device).manual_seed(0)), i["centre"][None, None])[0]
            near.append(close(p, g).any(0).float().mean().item())
            first.append(close(p[dis(*views(i, p)).argmax()][None], g).any().item())
    q, y = torch.cat(q), torch.cat(y) > 0
    order = ((q[y][:, None] > q[~y][None]).float().mean().item()) if y.any() and (~y).any() else float("nan")
    return dict(order=order, proposed=float(np.mean(near)) if near else float("nan"), first=float(np.mean(first)) if first else float("nan"))


def train(net, step, steps, lr, say):
    """AdamW with a moving average of the weights, which is what is returned."""
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1)
    mean = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(max(0., min(.999, 1 - 10 / steps))))
    total = 0.
    for n in range(1, steps + 1):
        loss = step(net)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step(), sch.step(), mean.update_parameters(net)
        total += loss.item()
        if n % max(steps // 4, 1) == 0:
            say(f"  step {n} of {steps}, loss {total / max(steps // 4, 1):.4f}")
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
        for i in fit:
            i["old"] = decode(gen.sample(i["points"][None], 2 * SAMPLES), i["centre"][None, None])[0]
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

    def denoise(m, items, name, count):
        g = []
        for i in items:
            k = i["pose"][i["good"] > 0] if name == "good" else i["best"]
            g.append(k[torch.randint(len(k), (count,), device=dev)] - F.pad(i["centre"], (0, 5)))
        p, x = turned(torch.stack([i["points"] for i in items]), torch.stack(g))
        s = torch.rand(len(p), device=dev)
        A = alpha_bar(s)[:, None, None]
        y = A.sqrt() * x + (1 - A).sqrt() * torch.randn_like(x)
        return ((A / (1 - A)).clamp(.05, 5.) ** .5 * F.smooth_l1_loss(m(y, s, m.tokens(p)), x, reduction="none", beta=.5)).mean()

    def gen_step(m):
        draw = lambda v: [v[k] for k in rng.integers(len(v), size=32)]
        return (1 - keep) * denoise(m, draw(has), "good", 8) + keep * denoise(m, draw(fit), "best", 16)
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
