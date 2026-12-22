"""Wollastonite. Reweight the mapping from casualties to round win.

Keep the GPU predictions fixed. Refit the conditional roster price
with equal clock, inverse square root of round count, or equal round
weight. Normalize training weights to unit mean and use identical
training scales. Mirror adds a team-centric compact difference model
in T orientation with a fitted side intercept. No held outcomes
enter the prices. Compare individual clocks, balanced rounds and
first misses with predictions fixed during series resampling.
"""

import numpy as np
import pandas as pd
from wollastonitescore16 import development, e, g, labels, m, read, sequence


def solve(x, y, w):
    weights = w / w.mean()
    coef = np.zeros(x.shape[1])
    penalty = np.r_[0.0, np.full(len(coef) - 1, 120.0)]
    for _ in range(25):
        pred = m.expit(x @ coef)
        grad = x.T @ (weights * (pred - y)) + penalty * coef
        if abs(grad).max() < 1e-5:
            return coef
        h = x.T @ ((weights * pred * (1 - pred))[:, None] * x) + np.diag(penalty)
        coef -= np.linalg.solve(h, grad)
    raise ValueError("no convergence")


def main():
    z, net, arms = read()
    d = development()[0]
    r = z["r"]
    frame = d.iloc[r].reset_index(drop=True)
    rounds, ix, count = np.unique(r, return_inverse=True, return_counts=True)
    first = e.first_crossing(z, np.ones(len(r)), 0)
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    dead = labels(z)[1]
    delta = (dead * (1 - 2 * ally.astype(int))).sum(1)
    base = np.c_[z["core"], z["margin"]]
    sign = np.where(z["u"] < 5, 1, -1)
    simple = np.c_[base[:, 4:7] - base[:, 7:10], z["margin"]] * sign[:, None]
    simple = np.c_[simple, base[:, 4] + base[:, 7], base[:, 3], base[:, 5] + base[:, 8]]
    win = z["win"].astype(float)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        p = sequence(arms[split + "_chain"], ally)[1]
        forecasts = {}
        for tag, x, power in (("clock", base, 0), ("root", base, 0.5), ("equal", base, 1), ("mirror", simple, 0)):
            flip = tag == "mirror"
            target = np.where((sign < 0) & flip, 1 - win, win)
            margin = delta * sign if flip else delta
            mass = np.where(((sign < 0) & flip)[:, None], p[:, ::-1], p)
            result = np.empty(len(r))
            for tr, te in zip(*cv, strict=True):
                v, st = m.transform(x, tr)
                b = solve(np.c_[v, 4 * margin[tr]], target[tr], count[ix[tr]].astype(float) ** (-power))
                table = m.expit((st(x[te]) @ b[:-1])[:, None] + 4 * b[-1] * np.arange(-5, 6))
                result[te] = (table * mass[te]).sum(1)
            forecasts[tag] = np.where((sign < 0) & flip, 1 - result, result)
        forecasts["mix"] = (forecasts["mirror"] + forecasts["clock"]) / 2
        print(split, {k: round(((v - win) ** 2).mean().item(), 8) for k, v in forecasts.items()}, flush=True)
        for scope, i in (("all", np.arange(len(r))), ("first", first), ("balanced", None)):
            meta = frame.iloc[i] if i is not None else d.iloc[rounds]
            for tag in ("root", "equal", "mirror", "mix"):
                errors = []
                for name in ("clock", tag):
                    v = forecasts[name]
                    a = np.c_[(v - win) ** 2, ((v + net[split + "_real"]) / 2 - win) ** 2]
                    errors.append(a[i] if i is not None else np.stack([np.bincount(ix, w) / count for w in a.T], 1))
                g.summarize(rows, meta, "price", split, scope, "clock_vs_" + tag, ["win", "blend"], *errors)
    pd.DataFrame(rows).to_csv(m.OUT / "wollastoniteweight.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
