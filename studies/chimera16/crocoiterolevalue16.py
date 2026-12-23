"""Does losing a reported duelist have distinct value at fixed team losses?

Development-only. Group the exact two-second joint distribution into
6x6 team death counts x 2x2 source/victim states. Price realized states
inside training only. On test rows integrate the nonlinear prices over
all forecast states. Rotate the duelist slots separately on each side
and refit pricing, leaving casualty probabilities untouched.
"""

import numpy as np
import pandas as pd
from crocoitebranchduel16 import FILE
from crocoitebranchscore16 import BITS, designs, g, load, m, price, slices
from crocoitebuylinear16 import rotate

T, CT = BITS[:, :5].sum(1).astype(int), BITS[:, 5:].sum(1).astype(int)
STATES = 6 * 6 * 2 * 2


def group(p, i, j):
    """Compact all 1024 patterns without assuming independent deaths."""
    out = np.empty((len(p), STATES))
    for a, b in np.unique(np.c_[i, j], axis=0):
        rows = np.flatnonzero((i == a) & (j == b))
        key = 4 * (6 * T + CT) + BITS[:, a].astype(int) + 2 * BITS[:, b].astype(int)
        for start in range(0, len(rows), 512):
            idx = rows[start : start + 512]
            bins = STATES * np.arange(len(idx))[:, None] + key
            out[idx] = np.bincount(bins.ravel(), weights=p[idx].ravel(), minlength=len(idx) * STATES).reshape(
                -1, STATES
            )
    np.testing.assert_allclose(out.sum(1), 1, atol=2e-5)
    return out


def value(x, y, z, code, cv, p, rotated):
    q = np.arange(len(y))
    i, j = z["i"], z["j"]
    side = np.where(i < 5, 1.0, -1.0)[:, None]
    if rotated:
        peer = rotate(z["live"])
        i, j = peer[q, i], peer[q, j]
    mass = group(p, i, j)
    realized = 4 * (6 * T[code] + CT[code]) + BITS[code, i].astype(int) + 2 * BITS[code, j].astype(int)
    k = np.arange(STATES)
    t, c = k // 24, k // 4 % 6
    a, b = k % 2, k // 2 % 2
    # At fixed team counts, distinguish source death, victim death and both.
    # Center each indicator on a uniform draw among its own living side.
    nt = z["live"][:, :5].sum(1, keepdims=True)
    nc = z["live"][:, 5:].sum(1, keepdims=True)
    pa = np.where(side > 0, t / nt, c / nc)
    pb = np.where(side > 0, c / nc, t / nt)
    features = [
        np.broadcast_to(c - t, mass.shape),
        side * (c + t),
        side * (a - pa),
        side * (b - pb),
        side * (a * b - pa * pb),
    ]
    labels = np.column_stack([f[q, realized] for f in features])
    preds = {}
    for tr, te in zip(*cv, strict=True):
        base, scale = m.transform(x, tr)
        test = scale(x[te])
        for name, size in (("counts", 2), ("role", 5)):
            if rotated and name == "counts":
                continue
            beta = m.logistic(np.c_[base, 4 * labels[tr, :size]], y[tr], penalty=120)
            logits = (test @ beta[:-size])[:, None] + sum(
                4 * w * f[te] for w, f in zip(beta[-size:], features[:size], strict=True)
            )
            preds.setdefault(name, np.zeros(len(y)))[te] = (mass[te] * m.expit(logits)).sum(1)
    return preds


def main():
    d, z, code = load()
    y = d.win.to_numpy()[z["r"]].astype(float)
    x = designs(d, z)["surviving"]
    units = slices(z)
    delta = CT - T
    projection = np.eye(11)[delta + 5]
    rows = []
    with np.load(FILE) as bank:
        for key in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(bank[key], z[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = bank[split + "_pair"]
            cost, direct = price(x, y, delta[code], cv)
            preds = value(x, y, z, code, cv, p, False)
            preds["rotated"] = value(x, y, z, code, cv, p, True)["role"]
            preds["margin"] = ((p @ projection) * cost).sum(1)
            preds["direct"] = direct
            for scope, (r, reduce) in units.items():
                err = {name: reduce(((v - y) ** 2)[:, None]) for name, v in preds.items()}
                for name, v in err.items():
                    if name != "role":
                        g.summarize(
                            rows,
                            d.iloc[r].reset_index(drop=True),
                            "survival",
                            split,
                            scope,
                            name + "_vs_role",
                            ["win"],
                            v,
                            err["role"],
                        )
                if scope == "round":
                    print(split, {k: round(float(v.mean()), 7) for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterolevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
