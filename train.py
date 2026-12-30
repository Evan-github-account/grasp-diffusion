"""Trains both networks from nothing, with your own labelled frames.

    python train.py training/                                  writes weights/trained.pt
    python predict.py scene.npz --weights weights/trained.pt

Needs many frames: hundreds with labels on most objects. With fewer, finetune.py gives better results. The files are the same as for
finetune.py. Every fifth frame is kept out of the training, and the released networks are tested on these frames too, for comparison.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from finetune import Bag, Labels, denoise, rate, train, views
from grasp_diffusion.model import Generator, LargeJudge, judge_of
from grasp_diffusion.predictor import WEIGHTS, GraspPredictor

GRASPS = 32                                                         # noisy grasps per object in one step


def mirrored(x, e):
    """Height maps mirrored along and across the opening at random, with noise."""
    for axis, k in ((2, 1), (3, 2)):
        m = torch.rand(len(x), device=x.device) < .5
        x = torch.where(m[:, None, None, None], x.flip(axis), x)
        e = torch.cat([e[:, :k], torch.where(m[:, None], -e[:, k:k + 1], e[:, k:k + 1]), e[:, k + 1:]], 1)
    return torch.cat([x[:, :1] + .02 * torch.randn_like(x[:, :1]) + .03 * torch.randn(len(x), 1, 1, 1, device=x.device), x[:, 1:]], 1), e


def fit(folder, out=WEIGHTS.with_name("trained.pt"), steps=30000, score_steps=15000, batch=96, device=None, seed=0, say=print):
    """steps: generator, score_steps: discriminator, batch: objects per step. Returns the numbers on the held-out frames: released, trained."""
    files, start = sorted(Path(folder).glob("*.npz")), time.time()
    if len(files) < 5:
        raise SystemExit(f"{folder}: {len(files)} training files, at least 5 are needed (hundreds are recommended)")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = GraspPredictor(device=device, removal=None)
    dev, D = net.net.dev, Labels(files, net)
    test = set(rng.permutation(len(files))[:max(1, len(files) // 5)].tolist())
    items, held = [i for i in D.items if i["frame"] not in test], [i for i in D.items if i["frame"] in test]
    good, bad = D.count(set(range(len(files))) - test)
    say(f"{len(files)} frames, {len(test)} of them held out | training: {len(items)} objects, {good} good, {bad} bad | held out: %d good, %d bad" % D.count(test))
    if not good or not bad or not held:
        raise SystemExit("Good and bad grasps are needed, and labelled objects in the held-out frames too")

    # generator: good grasps of each object, relative to its centre
    has = [i for i in items if i["good"].any()]
    bag = Bag([i["pose"][i["good"] > 0] for i in has], has)

    def gen_step(m):
        p, g = bag.draw(batch, GRASPS)
        return denoise(m, p, g + torch.randn_like(g) * torch.tensor([.0015, .0015, .0015, .03, 0, 0, 0], device=dev))      # labels are not exact
    say("generator")
    gen = train(Generator(holes=True).to(dev).train(), gen_step, steps, 6e-4, say)

    # discriminator: as many good as bad grasps
    x, e = (torch.cat(v) for v in zip(*(views(i, i["pose"]) for i in items)))
    y = torch.cat([i["good"] for i in items])
    yes, no = torch.nonzero(y > 0)[:, 0], torch.nonzero(y == 0)[:, 0]

    def dis_step(m):
        k = torch.cat([v[torch.randint(len(v), (4 * batch,), device=dev)] for v in (yes, no)])
        return F.binary_cross_entropy_with_logits(m(*mirrored(x[k], e[k])), y[k])
    say("discriminator")
    dis = train(LargeJudge(holes=True).to(dev).train(), dis_step, score_steps, 2e-3, say)

    old = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    a, b = rate(net.net.gen, judge_of(old["discriminator"]).to(dev).eval(), held), rate(gen, dis, held)
    cpu = lambda m: {k: v.detach().cpu() for k, v in m.state_dict().items()}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(generator=cpu(gen), discriminator=cpu(dis), version=1), out)
    say(f"\nheld-out frames ({sum(len(i['pose']) for i in held)} labels)          released  trained")
    for k, t in (("order", "good label scored above bad one"), ("proposed", "good labels that are proposed"), ("first", "highest score is a good label")):
        say(f"  {t:<36} {100 * a[k]:5.1f} %  {100 * b[k]:5.1f} %")
    say(f"\n{out}  ({time.time() - start:.0f} s on {dev})")
    return a, b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="training files")
    ap.add_argument("--out", default=str(WEIGHTS.with_name("trained.pt")))
    ap.add_argument("--steps", type=int, default=30000, help="of the generator")
    ap.add_argument("--score-steps", type=int, default=15000, help="of the discriminator")
    ap.add_argument("--batch", type=int, default=96, help="objects per step; smaller needs less memory")
    ap.add_argument("--device", choices=["cuda", "cpu"])
    a = ap.parse_args()
    if Path(a.out).resolve() == WEIGHTS.resolve():
        ap.error("--out would replace the released weights")
    fit(a.folder, Path(a.out), a.steps, a.score_steps, a.batch, a.device)


if __name__ == "__main__":
    main()
