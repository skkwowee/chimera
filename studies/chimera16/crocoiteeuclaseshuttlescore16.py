"""Separate the probability of a reply from identity, holding each first branch fixed."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclaseweftinfluence16 import forecasts


def store(k):
    return OUT / ("crocoiteeuclaseshuttle" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    q = read("integrate", store)
    r = n["r"]
    y = b["win"][src]
    multi = (count >= 3).any(1)
    for k, _, warp in forecasts(b, src):
        variants = {
            name: q[k + name]
            for name in [
                "weavenow",
                "healthnow",
                "routenow",
                "lossnow",
                "travelnow",
                "kitnow",
                "fullnow",
                "fullpair",
                "fullspace",
                "fullwrong",
                "fullshuffle",
                "fulldamage",
                "fullsimple",
            ]
        }
        variants["warp"] = warp
        for name in ["weave", "loss", "full"]:
            variants[name + "adjust"] = (warp + q[k + name + "now"] - q[k + name + "simple"]).clip(0, 1)
        pairs = [("fullnow", name) for name in variants if name != "fullnow" and not name.endswith("adjust")] + [
            ("lossnow", "weavenow"),
            ("healthnow", "weavenow"),
            ("routenow", "healthnow"),
            ("lossnow", "routenow"),
            ("fulladjust", "warp"),
            ("fulladjust", "weaveadjust"),
            ("lossadjust", "warp"),
        ]
        err = {tag: ((p - y) ** 2)[:, None] for tag, p in variants.items()}
        for scope, mask in dict(all=r >= 0, choice=multi).items():
            before = len(rows)
            compare(rows, d, r, mask, 0, scope, k[:-1], err, pairs, ["win"])
            for item, (left, right) in zip(rows[before:], pairs, strict=True):
                delta = abs(variants[left] - variants[right])[mask]
                item.update(mean_shift=delta.mean(), max_shift=delta.max(), over_point=(delta >= 0.01).sum())
        assert (np.abs(q[k + "fullnow"] - q[k + "fullshuffle"]) <= q[k + "bound"] + 1e-10).all()
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseshuttlescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
