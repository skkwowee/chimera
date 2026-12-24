"""Paired CT motion in half-second windows around a teammate death vs no loss."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasebobbin" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    m = read("match", store)

    def metrics(z):
        return np.c_[z[:, 0], z[:, 1], z[:, 1] - z[:, 0], z[:, 2], z[:, 3], z[:, 3] - z[:, 2], z[:, 5] - z[:, 4]]

    err = {name: metrics(m[name]) for name in ["left", "right"]}
    for k, scope in enumerate(["any", "map", "series"]):
        for tag, mask in [("all", m["r"] >= 0), ("multi", m["multi"])]:
            keep = (m["scope"] == k) & mask
            before = len(rows)
            compare(
                rows,
                d,
                m["r"],
                keep,
                32,
                scope + tag,
                "descriptive",
                err,
                [("left", "right")],
                ["pre", "post", "change", "speedpre", "speedpost", "speedchange", "facechange"],
            )
            for row in rows[before:]:
                row.update(
                    controls=len(np.unique(m["control"][keep])), gap=np.median(abs(m["r0"][keep] - m["r1"][keep]))
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebobbinshift.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
