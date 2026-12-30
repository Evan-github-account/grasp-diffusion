"""Recomputes the numbers of the README from results/.

new_piles_test.csv: every object of a pile, picked with position errors and the movements of the arm, default settings.
conveyor_test.csv: picks from the moving conveyor, version 1.1.0.
"""
import csv
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
SETS = dict(before="household objects", damaged="severe damage", soft="with bags and film", clear="and clear items", glass="mostly clear packaging", cnd="all, with construction",
            construction="construction material", unseen="unusual shapes")


def line(name, y):
    print(f"  {name:<24} {y.sum()} of {len(y)} = {100 * y.mean():.1f} % +- {196 * (y.var() / len(y)) ** .5:.1f}")


def main():
    r = list(csv.DictReader(open(RESULTS / "new_piles_test.csv")))
    s, y, q, c = np.array([x["set"] for x in r]), np.array([int(x["success"]) for x in r]), np.array([float(x["score"]) for x in r]), np.array([x["clear"] == "1" for x in r])
    print("every object of a pile, movements of the arm")
    for k, name in SETS.items():
        line(name, y[s == k])
    line("all", y), line("clear items only", y[c])
    print(f"  Brier score              {((y - q) ** 2).mean():.3f}")
    for a in (.5, .6, .7, .8, .9):
        u = (q >= a) & (q < a + .1 + 1e-9 * (a > .85))
        print(f"  score {a:.1f} to {a + .1:.1f}: {100 * y[u].mean():.0f} % of {u.sum()}")

    k = [x["result"] for x in csv.DictReader(open(RESULTS / "conveyor_test.csv"))]
    print(f"\nmoving conveyor, version 1.1.0\n  {k.count('ok')} of {len(k)} = {100 * k.count('ok') / len(k):.1f} %, {k.count('lost')} lost on the way")


if __name__ == "__main__":
    main()
