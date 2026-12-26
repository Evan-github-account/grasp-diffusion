"""Recomputes the numbers of the README from results/held_out_scores.npz.

label (n, 48): label score of every generated grasp; predicted (n, 48): score of the discriminator; best_label (n,): best labelled grasp.
"""
from pathlib import Path

import numpy as np


def main():
    z = np.load(Path(__file__).resolve().parents[1] / "results/held_out_scores.npz")
    q, p = z["label"], z["predicted"]
    chosen = q[np.arange(len(q)), p.argmax(1)]
    print(f"object views                         {len(q)}")
    print(f"mean label score, one random sample  {q.mean():.3f}")
    print(f"mean label score, chosen grasp       {chosen.mean():.3f}")
    print(f"mean label score, best of 48         {q.max(1).mean():.3f}")
    print(f"mean label score, best label         {z['best_label'].mean():.3f}")
    print(f"objects with a good grasp (> 0.4)    {(q.max(1) > .4).mean():.3f}")
    print(f"correlation of score and label       {np.corrcoef(q.ravel(), p.ravel())[0, 1]:.3f}")


if __name__ == "__main__":
    main()
