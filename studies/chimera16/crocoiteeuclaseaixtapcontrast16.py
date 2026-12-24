"""Contrast cue sources and alternative bearings at the same CT update."""

from functools import partial

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtaprelay16 import OUT, augment, compare, features, folds, grid, prepare


def pairdata(d, o, h, v, designs, target):
    pack = augment(d, o, h, v, designs, target)
    x = o["x"][:, -1]
    u = o["u"][h]
    vec = x[h, v, 2:5] - x[h, u, 2:5]
    vec[:, 2] += -19 - 14 * x[h, v, 7] + 18 * x[h, u, 7]
    direction = vec / np.linalg.norm(vec, axis=1).clip(1)[:, None]
    return pack, direction


def main():
    b, d, r, ids, lag, delay, y, packed, source = prepare(partial(features, extra=pairdata))
    (h, z, target, groups), direction = packed
    ix = ids[h]
    rr = r[ix]
    a, c = np.where(h[:, None] == h[None, :])
    distinct = (direction[a] * direction[c]).sum(1) < np.cos(np.deg2rad(30))
    a, c = a[distinct], c[distinct]
    fresh = z["fresh"][:, -2:].astype(bool)
    subsets = {}
    counts = []
    for i, tag in enumerate(["gun", "step"]):
        match = fresh[a, i] & ~fresh[c, i]
        if i == 1:
            match &= z["base"][a, -2] == 0
        for scope, flag in dict(
            all=match,
            blocked=match & groups["no_ray"][a] & groups["no_ray"][c],
            isolated=match & groups["isolated"][a] & groups["isolated"][c],
        ).items():
            key = tag + "_" + scope
            left, right = a[flag], c[flag]
            subsets[key] = (left, right)
            counts.append(
                dict(
                    scope=key,
                    pairs=len(left),
                    reads=len(np.unique(h[left])),
                    rounds=len(np.unique(rr[left])),
                    series=len(np.unique(d.iloc[rr[left]].series)),
                    source_only=sum((target[left, 1] == 1) & ~target[right, 1]),
                    other_only=sum((target[right, 1] == 1) & ~target[left, 1]),
                    both=sum(target[left, 1] & target[right, 1]),
                )
            )
    print(pd.DataFrame(counts), flush=True)
    rows = []
    for k, tr, te in folds(b, source[ix]):
        assert not tr[te, np.arange(len(ix))].any()
        weights = tr / np.bincount(rr)[rr]
        pred = {}
        for name in ["fresh", "base", "end", "wrong"]:
            x = z[name]
            pen = np.full((len(tr), x.shape[1] + 1), 15.0)
            pen[:, :10] = 5
            pred[name] = grid(x, target[:, 1] * 0.998 + 0.001, weights, pen)[te, np.arange(len(ix))]
        for key, (left, right) in subsets.items():
            if len(np.unique(d.iloc[rr[left]].series)) < 5:
                continue
            assert (te[left] == te[right]).all()
            obs = target[left, 1].astype(float) - target[right, 1]
            values = {}
            for name, p in pred.items():
                values[name] = np.c_[
                    p[left],
                    p[right],
                    p[left] - p[right],
                    (p[left] - p[right] - obs) ** 2,
                    (p[left] - target[left, 1]) ** 2,
                    (p[right] - target[right, 1]) ** 2,
                ]
            values["observed"] = np.c_[target[left, 1], target[right, 1], obs, np.zeros((len(obs), 3))]
            values["zero"] = np.zeros_like(values["observed"])
            compare(
                rows,
                d,
                rr[left],
                left >= 0,
                0,
                key,
                k[:-1],
                values,
                [("fresh", "base"), ("fresh", "wrong"), ("fresh", "end"), ("observed", "zero")],
                ["source", "other", "gap", "gap_mse", "source_brier", "other_brier"],
            )
    for name, values in [("tapcontrast", rows), ("tapcontrastcounts", counts)]:
        df = pd.DataFrame(values)
        if name == "tapcontrast":
            df = df[
                ~(
                    (df.design == "observed_vs_zero")
                    & (~df.endpoint.isin(["source", "other", "gap"]) | (df.split != "strict"))
                )
            ]
        df.to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
