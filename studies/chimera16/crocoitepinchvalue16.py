"""Refit the Purse path price once per split. Reuse the held-out
conditional win table for all alternative path distributions."""

import numpy as np
import omphacitecue16 as m
from crocoitepursejoint16 import FILE as PREV
from crocoitepursesite16 import ROOT, build, g, objective

FILE = ROOT / "crocoitepinchvalue-table-local.npz"


def price(table, prob, illegal):
    clean = prob * (~illegal)
    clean /= clean.sum(1, keepdims=True)
    return (table * clean).sum(1)


def main():
    z, d, a, x, preds = build()
    s = a["s"]
    _, make = objective(z, d, a)
    state = np.c_[x["both"], make("full")]
    y = a["win"]
    path = a["path"]
    t, c = a["t"], a["c"]
    gap = np.log((t.clip(0) + 0.5) / (c.clip(0) + 0.5))
    delta = np.stack(
        [
            4 * a["margin"],
            4 * (gap - gap[:, :1]),
            (a["margin"] == 0) * 2.0,
            np.broadcast_to(np.array([0, 0, 0, 2, 2, 2, 2, 0]), t.shape),
        ],
        2,
    )
    bank = dict(s=s, y=y, illegal=a["illegal"], thin=a["thin"])
    with np.load(PREV) as prior:
        np.testing.assert_array_equal(s, prior["s"])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            table = np.zeros_like(t, dtype=float)
            for train, test in zip(tr[:, s], te[:, s], strict=True):
                i = np.flatnonzero(train)
                j = np.flatnonzero(test)
                xx, transform = m.transform(state, i)
                xt = transform(state[j])
                obs = delta[i, path[i]]
                n = xx.shape[1]
                b = m.logistic(np.c_[xx, obs, np.zeros(len(i))], y[i], penalty=120)
                odds = m.expit((xt @ b[:n])[:, None] + delta[j] @ b[n:-1])
                table[j] = np.where((t[j] > 0) & (c[j] > 0), odds, (c[j] == 0).astype(float))
            np.testing.assert_allclose(
                price(table, preds[split + "_both"], a["illegal"]), prior[split + "_fullpath"], atol=1e-8
            )
            bank[split] = table
            bank[split + "_direct"] = prior[split + "_fulldirect"]
            print(split, flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
