"""Recomputes the numbers of the README from results/.

arm_movement_test.csv: every object of a pile, picked with position errors and the movements of the arm; both versions of the weights.
conveyor_comparison.csv: both versions on the same runs of the moving conveyor. conveyor_test.csv: second final test of version 1.0.0.
removal_test.csv: picks of objects the stacking test keeps and removes. samples_test.csv: more generated grasps per object. Both with version 1.0.0.
"""
import csv
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    r = list(csv.DictReader(open(RESULTS / "arm_movement_test.csv")))
    print("every object of a pile, movements of the arm")
    for w, removal, refined, c in (("1.0.0", "geometry", "no", "highest score"), ("1.0.0", "geometry", "no", "random"), ("1.1.0", "geometry", "no", "highest score"),
                                   ("1.1.0", "geometry", "no", "random"), ("1.1.0", "model", "no", "highest score"), ("1.1.0", "model", "yes", "highest score")):
        k = [x for x in r if (x["weights"], x["removal"], x["refinement"], x["choice"]) == (w, removal, refined, c)]
        print(f"\n{w}, removal by {removal}, refinement: {refined}, choice: {c}")
        for n in ("household", "construction", "unseen", "all"):
            y = np.array([int(x["success"]) for x in k if n in (x["group"], "all")])
            print(f"  {n:<14} {y.sum()} of {len(y)} = {100 * y.mean():.1f} % +- {196 * (y.var() / len(y)) ** .5:.1f}")
        y, q = np.array([int(x["success"]) for x in k]), np.array([float(x["score"]) for x in k])
        print(f"  Brier score    {((y - q) ** 2).mean():.3f}   " + "   ".join(f"score {a:.1f}-{a + .1:.1f}: {100 * y[u].mean():.0f} %" for a in (.5, .7, .9) for u in [(q >= a) & (q < a + .1 + 1e-9)] if u.any()))

    r = list(csv.DictReader(open(RESULTS / "conveyor_comparison.csv")))
    print("\nmoving conveyor, the same 28 runs")
    for w in ("1.0.0", "1.1.0"):
        k = [x["result"] for x in r if x["weights"] == w]
        print(f"  {w}: {k.count('ok')} of {len(k)} = {100 * k.count('ok') / len(k):.1f} %, {k.count('lost')} lost on the way")
    k = [x["result"] for x in csv.DictReader(open(RESULTS / "conveyor_test.csv"))]
    print(f"  1.0.0, second final test: {k.count('ok')} of {len(k)}")

    r = list(csv.DictReader(open(RESULTS / "removal_test.csv")))
    print("\nstacking test")
    for b, n in (("0", "not below another object"), ("1", "below another object")):
        k = [x for x in r if x["below_another"] == b]
        t = sum(int(x["tries"]) for x in k)
        print(f"  {n:<26} {len(k)} objects, {100 * sum(int(x['successes']) for x in k) / t:.1f} % picked, others lifted too in {100 * sum(int(x['tries_with_others_lifted']) for x in k) / t:.1f} %")
    r = list(csv.DictReader(open(RESULTS / "samples_test.csv")))
    print("\ngrasps generated per object")
    for n in ("48", "96", "192", "384"):
        k = [x for x in r if x["samples"] == n]
        print(f"  {n:>4}: {100 * np.mean([x['allowed'] == '1' for x in k]):.1f} % of {len(k)} objects have an allowed grasp, {100 * np.mean([int(x['successes_of_3']) / 3 for x in k]):.1f} % picked")


if __name__ == "__main__":
    main()
