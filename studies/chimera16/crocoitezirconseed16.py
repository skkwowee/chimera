"""Prespecified equal combination across two seeds, within development."""

import numpy as np
import pandas as pd
from crocoitezirconrep16 import FILE as REP
from crocoitezirconscore16 import (
    FIELD,
    FILE,
    NET,
    OUT,
    PEEK,
    TABLE,
    decode,
    development,
    forecast,
    price,
    project,
    sample,
    score,
    truth,
    units,
)


def main():
    z = sample()
    d = development()[0]
    rows = []
    with (
        np.load(FILE) as f,
        np.load(REP) as rep,
        np.load(FIELD) as field,
        np.load(NET) as net,
        np.load(PEEK) as peek,
        np.load(TABLE) as bank,
    ):
        s = f["s"]
        ix = np.searchsorted(bank["s"], s)
        np.testing.assert_array_equal(s, bank["s"][ix])
        np.testing.assert_array_equal(s, rep["s"])
        ids, r = np.unique(z["r"][s], return_inverse=True)
        actual = f["nextedge"]
        plan = units(dict(r=ids), r, dict(all=s >= 0, clear=z["view"][s, 7].any((1, 2))))
        y = truth(f)
        idx = np.arange(len(s))
        for split in ("strict", "teams", "maps"):
            v, i, e, mass, group, make = forecast(z, f, field, net, peek, split)
            other = forecast(z, rep, field, net, peek, split)[-1]
            first = make("full")
            repeat = other("full")
            costs = {}
            for mode in ("original", "repeat", "transfer", "mean", "static", "silent"):
                if split != "strict" and mode == "silent":
                    continue
                if mode == "original":
                    q = first
                elif mode == "repeat":
                    q = repeat
                elif mode == "transfer":
                    q = make(mode)
                elif mode == "mean":
                    q = (first + repeat) * 0.5
                else:
                    q = (make(mode) + other(mode)) * 0.5
                _, second, raw = decode(v, i, e, mass, group, q)
                hit = second[idx, actual]
                path = project(raw, f["feed"])["path"]
                win = price(bank[split][ix], path, bank["illegal"][ix])
                costs[mode] = np.c_[
                    1 - 2 * hit + (second**2).sum(1),
                    -np.log(hit.clip(1e-12)),
                    (second[:, 50] - (actual == 50)) ** 2,
                    ((path - y["path"]) ** 2).sum(1),
                    (win - bank["y"][ix]) ** 2,
                ]
            for ref in ("repeat", "mean"):
                score(rows, d, plan, split, "board", costs, ["second", "log", "occurs", "path", "win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitezirconseed.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
