"""Pectolite. Check motion forecasts through to roster and round prices.

Use Wollastonite's price for each possible casualty margin. First and
After use a single reading per round or per recent kill respectively.
Series intervals condition on forecasts. Development only.
"""

import numpy as np
import pandas as pd
from pectolitenet16 import FILE
from wollastonitescore16 import FOCAL, PRIOR, development, e, estimate, g, labels, m, sequence


def read(file):
    with np.load(PRIOR) as f:
        z = dict(f)
    with np.load(FOCAL) as f:
        net = {k: f[k] for k in f.files if k.endswith("_real")}
    with np.load(file) as f:
        for k in ("r", "u", "t"):
            np.testing.assert_array_equal(f[k], z[k])
        arms = dict(f)
    return z, net, arms


def evaluate(file, comparisons, dest):
    z, net, arms = read(file)
    d = development()[0]
    r = z["r"]
    meta = d.iloc[r].reset_index(drop=True)
    first, dead = labels(z)
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    delta = (dead * (1 - 2 * ally.astype(int))).sum(1)
    both = dead[:, :5].any(1) & dead[:, 5:].any(1)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        cost = estimate(z, cv, delta)
        direct = net[split + "_real"]
        scores = {}
        for tag, v in arms.items():
            if not tag.startswith(split + "_"):
                continue
            key = tag.split("_")[1]
            p, mass, two, many = sequence(v, ally)
            assert p[~z["live"]].max() < 1e-6
            win = (mass * cost).sum(1)
            scores[key] = np.c_[
                ((v[:, :11] - np.eye(11)[first]) ** 2).sum(1),
                ((p - dead) ** 2).sum(1) / z["live"].sum(1),
                ((mass - np.eye(11)[delta + 5]) ** 2).sum(1),
                (two - both) ** 2,
                (many - (dead.sum(1) >= 2)) ** 2,
                (win - z["win"]) ** 2,
                ((direct + win) / 2 - z["win"]) ** 2,
            ]
        names = ["first_victim", "death", "balance", "both", "many", "win", "blend"]
        for scope, i in (
            ("all", np.arange(len(r))),
            ("first", e.first_crossing(z, np.ones(len(r)), 0)),
            ("after", np.flatnonzero(z["first"])),
        ):
            for a, b in comparisons:
                if a not in scores or b not in scores:
                    continue
                g.summarize(
                    rows, meta.iloc[i], "brier", split, scope, a + "_vs_" + b, names, scores[a][i], scores[b][i]
                )
        print(split, {k: np.round(v.mean(0), 6).tolist() for k, v in scores.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / dest, index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate(
        FILE,
        [
            ("short", "age"),
            ("age", "six"),
            ("short", "six"),
            ("short", "aim"),
            ("six", "aim"),
            ("static", "aim"),
            ("shuffle", "aim"),
        ],
        "pectolitescore.csv",
    )
