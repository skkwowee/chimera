"""Attribute paired Brier differences to disjoint realized times with fixed denominators."""

import numpy as np
import pandas as pd
from crocoiteeuclaseembersequence16 import load_data, score, units
from crocoiteeuclasejoltside16 import OUT, SPLITS, load, store


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    f, _ = load_data()
    groups = units(dict(r=ids), r, dict(all=f["keep"]))
    t = f["times"][:, 0]
    y = f["y"][:, 25:].sum(1)
    hit = f["y"].any(1)
    np.testing.assert_array_equal(t[f["keep"]] <= 192, hit[f["keep"]])
    m = np.c_[t <= 32, (t > 32) & (t <= 96), (t > 96) & (t <= 192), t > 192]
    rows = []
    with np.load(store("roll")) as net:
        for split in SPLITS:
            vals = {}
            for name in ("inlet", "guard_roundHalf", "guard_round", "guard_single", "link_round"):
                a = net[split + "_" + name + "_first"]
                risk = a[:, 25:].sum(1)
                total = a.sum(1)
                loss = (risk - y) ** 2 + (total - risk - (hit - y)) ** 2 + (total - hit) ** 2
                vals[name] = np.c_[loss, loss[:, None] * m, loss * (t > 32)]
            score(
                rows,
                d,
                groups,
                split,
                "time",
                vals,
                ["all", "instant", "middle", "late", "quiet", "afterHalf"],
                "inlet",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejoltlead.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
