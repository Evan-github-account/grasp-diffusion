"""Recomputes the numbers of the README from results/.

held_out_scores.npz: label (n, 48) = label score of every generated grasp; predicted (n, 48) = score of the discriminator; best_label (n,) = best labelled grasp.
further_objects.npz: outcome y and score q of every pick with position errors. conveyor_test.csv: picks with the simulated arm.
"""
import csv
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
    z = np.load(Path(__file__).resolve().parents[1] / "results/further_objects.npz")
    r = list(csv.DictReader(open(Path(__file__).resolve().parents[1] / "results/conveyor_test.csv")))
    print("\nsuccessful picks    every object of a pile     moving conveyor (second test)")
    for n in ("household", "construction", "unseen", "all"):
        y = np.concatenate([z[f"{k}/y"] for k in ("household", "construction", "unseen") if n in (k, "all")])
        c = [x["result"] == "ok" for x in r if n in (x["group"], "all")]
        print(f"  {n:<16} {100 * y.mean():5.1f} % of {len(y):<6}         {sum(c)} of {len(c)}")


if __name__ == "__main__":
    main()
