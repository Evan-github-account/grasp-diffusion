"""Fine-tuning on a few frames whose labels follow a simple rule."""
from pathlib import Path

import numpy as np
import pytest
import torch

import finetune
import train
from grasp_diffusion import GraspPredictor
from grasp_diffusion.predictor import WEIGHTS

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    d = tmp_path_factory.mktemp("frames")
    p, files = GraspPredictor(device="cpu"), sorted(EXAMPLES.glob("*.npz"))
    for n in range(5):
        z = np.load(files[n % len(files)])
        r = p.predict(z["depth"] / 1000., z["K"], z["T"], z["area"], z["labels"])
        pose = np.c_[r["pos"], r["rot"], r["width"]]
        np.savez(d / f"{n}.npz", **{k: z[k] for k in ("depth", "K", "T", "area", "labels")}, pose=np.vstack([pose, pose + [0, 0, 0, np.pi / 2, 0, 0, 0]]),
                 good=np.r_[np.ones(len(pose), bool), np.zeros(len(pose), bool)])          # turned by 90 deg = bad
    before, after = finetune.finetune(d, out=d / "w.pt", steps=8, device="cpu", say=lambda *a: None)
    return d, before, after


def test_weights_can_be_used(result):
    d, before, after = result
    assert before.keys() == after.keys() and all(0 <= v <= 1 for v in after.values()) and before["order"] > .6
    a, b = (torch.load(f, weights_only=True) for f in (WEIGHTS, d / "w.pt"))
    changed = {k for k in ("generator", "discriminator") if any(not torch.equal(a[k][n], b[k][n]) for n in a[k])}
    assert changed == {"generator", "discriminator"}
    z = np.load(d / "0.npz")
    assert len(GraspPredictor(d / "w.pt", "cpu").predict(z["depth"] / 1000., z["K"], z["T"], z["area"], z["labels"])["pos"])


def test_training_from_nothing(result, tmp_path):
    d, _, _ = result
    released, new = train.fit(d, tmp_path / "t.pt", steps=8, score_steps=8, batch=8, device="cpu", say=lambda *a: None)
    assert released.keys() == new.keys()
    z = np.load(d / "0.npz")
    GraspPredictor(tmp_path / "t.pt", "cpu").predict(z["depth"] / 1000., z["K"], z["T"], z["area"], z["labels"])          # can be loaded and used


def test_too_few_frames(tmp_path):
    with pytest.raises(SystemExit, match="at least 5"):
        finetune.finetune(tmp_path)
    with pytest.raises(SystemExit, match="at least 5"):
        train.fit(tmp_path)
