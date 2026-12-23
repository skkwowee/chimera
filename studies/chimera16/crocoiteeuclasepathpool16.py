"""Marginalize directed pairs and compare with the same actor outcomes."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import score, units
from crocoiteeuclasepathexchange16 import FILE as ACTOR
from crocoiteeuclasepathpair16 import FILE, OUT, development, sample


def connect(a, b):
    q, j, u, v = a["q"], a["j"], a["u"], a["v"]
    keys = (4 * b["q"] + b["j"]) * 10 + b["u"]
    k = np.searchsorted(keys, (4 * q + j) * 10 + u)
    np.testing.assert_array_equal(keys[k], (4 * q + j) * 10 + u)
    pair = (4 * q + j) * 100 + 10 * u + v
    flip = np.searchsorted(pair, (4 * q + j) * 100 + 10 * v + u)
    np.testing.assert_array_equal(flip[flip], np.arange(len(q)))

    def aggregate(v):
        return -np.expm1(np.bincount(k, weights=np.log1p(-v.astype(float).clip(0, 1 - 1e-12)), minlength=len(keys)))

    return k, flip, aggregate


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(ACTOR) as b:
        np.testing.assert_array_equal(a["s"], b["s"])
        k, flip, aggregate = connect(a, b)
        q, s = b["q"], b["s"]
        y = b["y"][:, [0, 8, 9]]
        for col, m in [(6, 0), (3, 1), (0, 2)]:
            flag = aggregate(a["y"][:, col]) > 0.5
            print(col, flag.sum(), y[:, m].sum(), np.sum(flag != y[:, m]), flush=True)
        groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, blind=b["blind"]))
        for split in ("strict", "teams", "maps"):
            tag = split + "_"
            pp = {"actor": b[tag + "full"][:, [0, 8, 9]], "none": b[tag + "none"][:, [0, 8, 9]]}
            for name in ("full", "freeze", "quick", "wrong", "mute", "solo"):
                v = a[tag + name]
                p = np.c_[
                    aggregate((v[:, 6] + v[flip, 7]) / 2),
                    aggregate((v[:, 3] + v[flip, 4]) / 2),
                    aggregate((v[:, 0] + v[flip, 0]) / 2),
                ]
                pp[name] = p
            pp["blend"] = (pp["actor"] + pp["full"]) / 2
            pp["fast"] = (pp["actor"] + pp["quick"]) / 2
            score(
                rows,
                d,
                groups,
                split,
                "actor",
                {name: (p - y) ** 2 for name, p in pp.items()},
                ["kill", "hit", "contact"],
                "actor",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepathpool.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
