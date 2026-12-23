"""Competing death scores, including independent hazard pooling."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitekyanitenet16 import FILE, development, sample


def pool(p):
    h = -np.log1p(-p.clip(0, 1 - 1e-8))
    total = h.sum((1, 2), keepdims=True)
    return h * (-np.expm1(-total)) / total.clip(1e-12)


def models(a, split):
    out = {}
    for k in a.files:
        if not k.startswith(split + "_"):
            continue
        name = k[len(split) + 1 :]
        p = a[k].astype(float)
        if name == "binary":
            out["cap"] = p / p.sum((1, 2), keepdims=True).clip(1)
            p = pool(p)
        out[name] = p
    return out


def board(p, u):
    side = u < 5
    return np.column_stack([1 - p.sum((1, 2)), (p * side[:, :, None]).sum(1), (p * ~side[:, :, None]).sum(1)])


def main(bank=FILE, ref="mute", name="score"):
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(bank) as b:
        np.testing.assert_array_equal(a["s"], b["s"])
        s = a["s"]
        y = a["target"]
        u = a["u"].reshape(-1, 40)
        v = a["v"].reshape(-1, 40)
        groups = units(
            dict(r=z["r"][s]), np.arange(len(s)), dict(all=s >= 0, hidden=~a["visible"].reshape(-1, 40).any(1))
        )

        def costs(p):
            err = p.sum(2) - y.sum(2)
            none = err.sum(1) ** 2

            def group(index):
                return ((err[:, :, None] * (index[:, :, None] == np.arange(10))).sum(1) ** 2).sum(1)

            mass = np.c_[1 - p.sum((1, 2)), p.sum(2)]
            truth = np.c_[1 - y.sum((1, 2)), y.sum(2)]
            hit = np.argmax(p.sum(2), 1)
            return np.c_[
                none,
                (err**2).sum(1),
                group(u),
                group(v),
                ((mass - truth) ** 2).sum(1),
                -(truth * np.log(mass.clip(1e-12))).sum(1),
                1 - y.sum(2)[np.arange(len(y)), hit],
            ]

        def trade(p):
            err = p - y
            return np.c_[
                (err**2).sum((1, 2)),
                (err[:, :, 0] ** 2).sum(1),
                (err[:, :, 1] ** 2).sum(1),
                err[:, :, 1].sum(1) ** 2,
                ((board(p, u) - board(y, u)) ** 2).sum(1),
            ]

        for split in ("strict", "teams", "maps"):
            pp = models(b, split)
            score(
                rows,
                d,
                groups,
                split,
                "next",
                {k: costs(p) for k, p in pp.items()},
                ["quiet", "pair", "killer", "victim", "joint", "nll", "miss"],
                ref,
            )
            score(
                rows,
                d,
                groups,
                split,
                "trade",
                {k: trade(p) for k, p in pp.items() if k != "simple"},
                ["joint", "safe", "traded", "any_trade", "board"],
                ref,
            )
    pd.DataFrame(rows).to_csv(OUT / f"crocoitekyanite{name}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
