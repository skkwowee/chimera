"""Conditional choice vs distance, destination, identity and activity controls."""

import numpy as np
import pandas as pd
from crocoiteeuclasepivotscore16 import OUT, SPLITS, pair, panel, score, store, top, units


def evaluate(p, y):
    n = len(y)

    def marginal(v, a):
        return v.reshape(n, 5, 5).sum(a)

    return np.c_[
        top(p, y),
        top(marginal(p, 1), marginal(y, 1)),
        top(marginal(p, 2), marginal(y, 2)),
        ((p - y) ** 2).sum(1),
        -(np.log(p.clip(1e-10)) * y).sum(1),
    ]


def main():
    b, z, d, q, base, keep, site, plant = panel()
    ids, r = np.unique(z["r"][b["s"][q]], return_inverse=True)
    rows = []
    with (
        np.load(store("choice")) as a,
        np.load(store("event")) as e,
        np.load(store("field")) as f,
        np.load(store("net")) as net,
    ):
        valid = (e["kill"] >= 0) & keep
        mask = f["mask"]
        multi = valid & (mask.sum(1) > 1)
        y = (e["kill"][:, None] % 25 == np.arange(25)) * 1.0
        group = units(dict(r=ids), r, dict(multi=multi))
        both = multi & (mask.reshape(-1, 5, 5).any(1).sum(1) > 1) & (mask.reshape(-1, 5, 5).any(2).sum(1) > 1)
        sub = units(dict(r=ids), r, dict(both=both, early=multi & (plant >= 320), late=multi & (plant < 320)))
        for split in SPLITS:
            k = split + "_"
            p = {key[len(k) :]: a[key] for key in a if key.startswith(k)}
            p["uniform"] = mask / mask.sum(1, keepdims=True).clip(1)
            p["nearest"] = f["range"][:, 0, :, 0] * mask
            p["nearest"] /= p["nearest"].sum(1, keepdims=True).clip(1e-12)
            for h in ("path", "wrong", "action"):
                m = pair(net[k + "kill_" + h])
                p[h + "Joint"] = m / m.sum(1, keepdims=True).clip(1e-12)
            vals = {name: evaluate(v, y) for name, v in p.items()}
            for name in ("path", "carry"):
                score(rows, d, group, split, "choose", vals, ["pairMiss", "ctMiss", "tMiss", "brier", "log"], name)
            score(
                rows,
                d,
                sub,
                split,
                "subset",
                {k: vals[k][:, [0, 3]] for k in ("path", "carry", "wrong", "cue", "uniform")},
                ["pairMiss", "brier"],
                "path",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepivotrank.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
