"""Four possible responders and one no-return state."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitehambergiterace16 import FILE, ROUTE, development, sample


def panel(a, b, split):
    key = split + "_"
    pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}
    for name in ("solo", "full", "base", "direct"):
        pp["multi_" + name] = b[key + name][:, [3, 11]].reshape(-1, 4, 2).astype(float)
    for k, p in pp.items():
        pp[k] = p / p.sum((1, 2), keepdims=True).clip(1)
    return pp


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(ROUTE) as b:
        s = a["s"]
        for k in ("s", "q", "u"):
            np.testing.assert_array_equal(a[k], b[k])
        y = a["y"]
        groups = units(dict(r=z["r"][s]), np.arange(len(s)), dict(all=s >= 0))

        def loss(p):
            e = p.sum(2) - y.sum(2)
            total = e.sum(1) ** 2
            pair = (e**2).sum(1)
            miss = 1 - y.sum(2)[np.arange(len(y)), p.sum(2).argmax(1)]
            return np.c_[total, pair, total + pair, miss]

        def rapid(p):
            e = p[:, :, 0] - y[:, :, 0]
            return np.c_[e.sum(1) ** 2, (e**2).sum(1), 1 - y[np.arange(len(y)), p[:, :, 0].argmax(1), 0]]

        for split in ("strict", "teams", "maps"):
            pp = panel(a, b, split)
            score(
                rows,
                d,
                groups,
                split,
                "death",
                {k: loss(p) for k, p in pp.items()},
                ["death", "pair", "joint", "miss"],
                "solo",
            )
            score(
                rows,
                d,
                groups,
                split,
                "early",
                {k: rapid(p) for k, p in pp.items() if k != "simple"},
                ["death", "pair", "miss"],
                "solo",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitehambergiteorder.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
