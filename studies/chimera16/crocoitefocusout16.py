"""Distinguish shifts, deaths, unresolved combat and quiet in the same slots.
Fit outcome values only on training rounds. Use projected counts as a plug-in estimate."""

import numpy as np
import pandas as pd
from crocoitefocusact16 import FILE, development, g, opening, outcomes, prepare, sample
from crocoitefocusbase16 import BASE, curves, m, setup
from crocoitefocusreact16 import FILE as MOVE
from crocoitepulsevalue16 import updated
from crocoiteracescore16 import score


def count(p, r, i, n):
    return np.column_stack(
        [np.bincount(r, weights=a * side, minlength=n) for side in (i < 5, i >= 5) for a in p[:, :3].T]
    )


def main():
    d = development()[0]
    z = sample()
    b, allowed, target, _, make = prepare(d, z)
    q, ix = opening(z)
    x = updated(d, z)[q]
    r, i = np.where(allowed)
    act = outcomes(z, b, target)
    obs = np.eye(4)[act[r, i]]
    y = d.win.to_numpy()[b["r"]].astype(float)
    n = len(y)
    actual = count(obs, r, i, n)
    units = {"opening": (b["r"], lambda v: v)}

    def avg(loss, side):
        return np.bincount(r, weights=loss * side, minlength=n) / np.bincount(r, weights=side, minlength=n).clip(1)

    rows = []
    with np.load(FILE) as f, np.load(MOVE) as move, np.load(BASE) as h:
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            bank = curves(f, b, split)
            shift = curves(move, b, split)
            prior = curves(h, setup(z)[0], split)["prior"][ix]
            err = {}
            direct = np.zeros(n)
            values = {k: np.zeros(n) for k in bank}
            for tr, te in zip(*cv, strict=True):
                a, st = m.transform(x, tr)
                u = st(x[te])
                direct[te] = m.expit(u @ m.logistic(a, y[tr], penalty=120))
                beta = m.logistic(np.c_[a, 3 * actual[tr]], y[tr], penalty=120)
                for k, p in bank.items():
                    values[k][te] = m.expit(np.c_[u, 3 * count(p, r, i, n)[te]] @ beta)
            for k, p in bank.items():
                diff = (obs - p) ** 2
                joint = diff.sum(1)
                err[k] = np.c_[
                    avg(joint, i < 5),
                    avg(joint, i >= 5),
                    avg(diff[:, 0], i < 5),
                    avg(diff[:, 0], i >= 5),
                    avg(diff[:, 1], i >= 5),
                    avg(diff[:, 2], i >= 5),
                ]
            score(
                rows, d, units, split, "multi", err, ["t", "ct", "shift_t", "shift_ct", "death_ct", "fire_ct"], "full"
            )
            pred = dict(prior=prior, direct=direct, plug=values["full"])
            for k, v in values.items():
                pred[k] = (prior + v - direct).clip(0, 1)
            score(
                rows, d, units, split, "value", {k: ((p - y) ** 2)[:, None] for k, p in pred.items()}, ["win"], "prior"
            )
            errors = {
                k: np.c_[avg((v[r, i] - obs[:, 0]) ** 2, i < 5), avg((v[r, i] - obs[:, 0]) ** 2, i >= 5)]
                for k, v in shift.items()
            }
            errors["multi"] = err["full"][:, 2:4]
            score(rows, d, units, split, "direct", errors, ["t", "ct"], "multi")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitefocusout.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
