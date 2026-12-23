"""Separate row-specific volume from the changed conditional price.
Reassign within the same held fold and starting team sizes, no outcome matching."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigoscore16 import losses, score
from crocoiteeuclaselapisisolate16 import FILE, OUT, SPLITS, load
from crocoiteeuclasemicanet16 import FILE as NET
from scipy.special import expit, logit

GRID = np.indices((6, 6)).reshape(2, -1).T
N = GRID.sum(1)
D = GRID[:, 1] - GRID[:, 0]


def pool(q, group, by):
    _, ix, num = np.unique(group, return_inverse=True, return_counts=True)
    mat = np.eye(by.max() + 1)[by]
    mass = q @ mat
    # Sum joint tables then renormalize by margin. Exclude self where
    # there are donors with positive mass, otherwise retain the original.
    tot = np.zeros((len(num), 36))
    np.add.at(tot, ix, q)
    other = (tot[ix] - q).clip(min=0)
    den = (other @ mat)[:, by]
    out = np.divide(other * mass[:, by], den, out=q.copy(), where=den > 1e-14)
    np.testing.assert_allclose(out @ mat, mass, atol=1e-10)
    return out


def main():
    rows = []
    b, z, d, plan = load()
    size = b["alive"].reshape(-1, 2, 5).sum(-1)
    obs = b["y"].any(2).sum(1)
    with np.load(NET) as a, np.load(FILE) as f:
        for split in SPLITS:
            key = split + "_"
            fold = b[key + "te"].argmax(0)
            group = fold * 36 + size @ np.array([6, 1])
            for mode in ["one", "four"]:
                dist = a[key + mode][:, 39:]
                base = (dist * f[key + "base_price"]).sum(1)
                table = f[key + "volume_price"]
                exact = (dist * table).sum(1)
                offset = logit(exact) - logit(base)
                bias = np.bincount(fold, offset) / np.bincount(fold)
                values = {}
                margin = D + 5
                for k, q in dict(
                    exact=dist,
                    pooled=pool(dist, group, margin),
                    quiet=pool(dist, group, np.where(N == 0, 11, margin)),
                    swapped=dist.copy(),
                ).items():
                    if k == "swapped":
                        order = np.lexsort((np.random.default_rng(1802).random(len(q)), group))
                        donor = order.copy()
                        for part in np.split(order, np.where(np.diff(group[order]))[0] + 1):
                            donor[part] = np.roll(part, 1)
                        assert np.array_equal(group[donor], group)
                        denom = (dist @ np.eye(11)[margin])[:, margin]
                        q = np.divide(dist[donor] * denom, denom[donor], out=q, where=denom[donor] > 1e-14)
                        np.testing.assert_allclose(q @ np.eye(11)[margin], dist @ np.eye(11)[margin], atol=1e-10)
                    values[k] = np.c_[losses(b["win"], (q * table).sum(1)), (q @ N - obs) ** 2]
                for k, p in dict(base=base, bias=expit(logit(base) + bias[fold])).items():
                    values[k] = np.c_[losses(b["win"], p), (dist @ N - obs) ** 2]
                score(rows, d, {"all": plan["all"]}, split, mode, values, ["win", "nll", "count"], "exact")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemicaswap.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
