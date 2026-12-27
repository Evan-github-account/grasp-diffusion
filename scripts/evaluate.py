"""Recomputes the numbers of the README from results/.

held_out_scores.npz: label (n, 48) = label score of every generated grasp; predicted (n, 48) = score of the discriminator; best_label (n,) = best labelled grasp.
further_objects.npz: outcome y and score q of every pick with position errors. conveyor_test.csv: picks with the simulated arm.
removal_test.csv: picks of objects the stacking test keeps and removes. samples_test.csv: more generated grasps per object.
arm_movement_test.csv: every object of a pile with position errors and the movements of the arm.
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

    r = list(csv.DictReader(open(Path(__file__).resolve().parents[1] / "results/arm_movement_test.csv")))
    print("\nwith the movements of the arm    highest score        random choice")
    for n in ("household", "construction", "unseen", "all"):
        k = [[int(x["success"]) for x in r if n in (x["group"], "all") and x["choice"] == c] for c in ("highest score", "random")]
        print(f"  {n:<26} " + "    ".join(f"{100 * np.mean(v):5.1f} % of {len(v):<6}" for v in k))

    r = list(csv.DictReader(open(Path(__file__).resolve().parents[1] / "results/removal_test.csv")))
    print("\nstacking test")
    for b, n in (("0", "not below another object"), ("1", "below another object")):
        k = [x for x in r if x["below_another"] == b]
        t = sum(int(x["tries"]) for x in k)
        print(f"  {n:<26} {len(k)} objects, {100 * sum(int(x['successes']) for x in k) / t:.1f} % picked, others lifted too in {100 * sum(int(x['tries_with_others_lifted']) for x in k) / t:.1f} %")
    r = list(csv.DictReader(open(Path(__file__).resolve().parents[1] / "results/samples_test.csv")))
    print("\ngrasps generated per object")
    for n in ("48", "96", "192", "384"):
        k = [x for x in r if x["samples"] == n]
        print(f"  {n:>4}: {100 * np.mean([x['allowed'] == '1' for x in k]):.1f} % of {len(k)} objects have an allowed grasp, {100 * np.mean([int(x['successes_of_3']) / 3 for x in k]):.1f} % picked")


if __name__ == "__main__":
    main()
