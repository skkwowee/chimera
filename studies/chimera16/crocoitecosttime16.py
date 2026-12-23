"""Separate expected quick and later casualties with fixed death marginals."""

import numpy as np
import pandas as pd
from crocoitecosttrade16 import OUT, score, units
from crocoitecostvalue16 import EDGE, FILE, SIGN, TEN, context, development, g, m, riskbank, sample


def joint(risk, quick):
    v = np.zeros((len(risk), 11, 11))
    v[:, 5, 5] = 1
    for k, sign in enumerate(SIGN.astype(int)):
        a = risk[:, k, None, None]
        b = quick[:, k, None, None]
        v = (1 - a) * v + b * np.roll(v, sign, axis=1) + (a - b) * np.roll(v, sign, axis=2)
    np.testing.assert_allclose(v.sum((1, 2)), 1)
    return v


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(TEN) as b, np.load(EDGE) as e, np.load(FILE) as f:
        s, first, win, dead = [f[k] for k in ("s", "first", "win", "dead")]
        q, w = b["q"], b["w"]
        quick = np.zeros_like(dead)
        quick[q, w] = b["y"][:, 1]
        assert (quick <= dead).all()
        _, x, _, _ = context(z, d, s, np.full_like(s, 32), b["j"])
        ids, r = np.unique(z["r"][s], return_inverse=True)
        plan = units(dict(r=ids), r, dict(all=s >= 0, first=first))
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            risk = riskbank(b, e, split)
            a = b[split + "_full"]
            fast = np.zeros_like(dead)
            fast[q, w] = risk[q, w] * np.minimum(1, a[:, 1] / a[:, 0].clip(1e-9))
            table = np.zeros((len(s), 11, 11))
            grid = np.arange(-5, 6)
            for train, test in zip(tr[:, s], te[:, s], strict=True):
                xx, st = m.transform(x, train)
                beta = m.logistic(
                    np.c_[xx, 4 * (dead[train] @ SIGN), 2 * ((2 * quick[train] - dead[train]) @ SIGN)],
                    win[train],
                    penalty=120,
                )
                shift = 4 * beta[-2] * (grid[:, None] + grid) + 2 * beta[-1] * (grid[:, None] - grid)
                table[test] = m.expit((st(x[test]) @ beta[:-2])[:, None, None] + shift)
            mass = joint(risk, fast)
            pred = dict(
                full=(mass * table).sum((1, 2)),
                reverse=(mass.transpose(0, 2, 1) * table).sum((1, 2)),
                count=f[split + "_count"],
            )
            score(
                rows, d, plan, split, "clock", {k: ((v - win) ** 2)[:, None] for k, v in pred.items()}, ["win"], "full"
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitecosttime.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
