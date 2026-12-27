"""Recomputes the numbers of the README from results/.

arm_movement_test.csv: every object of a pile, picked with position errors and the movements of the arm, default settings.
conveyor_test.csv: picks from the moving conveyor.
"""
import csv
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    r = list(csv.DictReader(open(RESULTS / "arm_movement_test.csv")))
    print("every object of a pile, movements of the arm")
    for n in ("household", "construction", "unseen", "all"):
        y = np.array([int(x["success"]) for x in r if n in (x["group"], "all")])
        print(f"  {n:<14} {y.sum()} of {len(y)} = {100 * y.mean():.1f} % +- {196 * (y.var() / len(y)) ** .5:.1f}")
    y, q = np.array([int(x["success"]) for x in r]), np.array([float(x["score"]) for x in r])
    print(f"  Brier score    {((y - q) ** 2).mean():.3f}")
    for a in (.5, .6, .7, .8, .9):
        u = (q >= a) & (q < a + .1 + 1e-9)
        print(f"  score {a:.1f} to {a + .1:.1f}: {100 * y[u].mean():.0f} % of {u.sum()}")

    k = [x["result"] for x in csv.DictReader(open(RESULTS / "conveyor_test.csv"))]
    print(f"\nmoving conveyor\n  {k.count('ok')} of {len(k)} = {100 * k.count('ok') / len(k):.1f} %, {k.count('lost')} lost on the way")


if __name__ == "__main__":
    main()
