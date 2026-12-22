"""Serandite. Integrate timing branches before scoring.
Early and late each have ten possible first victims. Reverse swaps
continuation heads only at inference. Score against the two-second
single-window chain. Intervals resample series, fixing predictions.
"""

import numpy as np
import pandas as pd
from seranditephase16 import FILE as PHASE
from seranditescore16 import FILE, development, estimate, g, m, outcomes, read, scopes, sequence


def integrate(v, ally, reverse=False):
    weights = v[:, 1:21].reshape(-1, 2, 10)
    follow = v[:, 21:].reshape(-1, 2, 100)
    result = []
    for j in range(2):
        w = weights[:, j].astype(float)
        none = 1 - w.sum(1)
        p, mass, both, many = sequence(np.c_[none, w, follow[:, 1 - j if reverse else j]], ally)
        mass[:, 5] -= none
        result.append((p, mass, both, many))
    p, mass, both, many = [x + y for x, y in zip(*result, strict=True)]
    mass[:, 5] += v[:, 0]
    np.testing.assert_allclose(mass.sum(1), 1, atol=1e-6)
    return np.c_[v[:, 0], weights.sum(1)], p, mass, both, many


def main():
    z, net, arms = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    first, dead = outcomes(z, 128)
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    delta = (dead * (1 - 2 * ally.astype(int))).sum(1)
    sides = dead[:, :5].any(1) & dead[:, 5:].any(1)
    rows = []
    with np.load(PHASE) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cost = estimate(z, cv, delta)
            direct = net[split + "_real"]
            scores = {}
            names = ["first_victim", "death", "balance", "both", "many", "win", "blend"]
            for tag in ("base", "16", "32", "64", "shared", "reverse"):
                if tag == "base":
                    v = arms[split + "_128"]
                    one = v[:, :11]
                    p, mass, both, many = sequence(v, ally)
                else:
                    v = f[split + "_" + ("32" if tag == "reverse" else tag)]
                    one, p, mass, both, many = integrate(v, ally, tag == "reverse")
                assert p[~z["live"]].max() < 1e-6
                win = (mass * cost).sum(1)
                scores[tag] = np.c_[
                    ((one - np.eye(11)[first]) ** 2).sum(1),
                    ((p - dead) ** 2).sum(1) / z["live"].sum(1),
                    ((mass - np.eye(11)[delta + 5]) ** 2).sum(1),
                    (both - sides) ** 2,
                    (many - (dead.sum(1) >= 2)) ** 2,
                    (win - z["win"]) ** 2,
                    ((direct + win) / 2 - z["win"]) ** 2,
                ]
            for scope, i in scopes(z).items():
                for a, b in [("base", "16"), ("base", "32"), ("base", "64"), ("shared", "32"), ("reverse", "32")]:
                    g.summarize(
                        rows, meta.iloc[i], "brier", split, scope, a + "_vs_" + b, names, scores[a][i], scores[b][i]
                    )
            print(split, {k: v.mean(0).round(6).tolist() for k, v in scores.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "seranditetime.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
