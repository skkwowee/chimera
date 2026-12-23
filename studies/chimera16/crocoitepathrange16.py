"""Separate alignment effects by range and first alerts in each round.
Use eligible tuples equally within each round. For per-edge tests,
partition by pose-based attacker to target distance, with thresholds
fixed at 400 and 1000 game units. Do not select by future damage.
"""

import numpy as np
import pandas as pd
from crocoiteorderalert16 import development, endpoints, g, labels, local, m, order, read
from crocoitepathaim16 import FILE, RAYS, align, eye


def groups(b, bank, mask):
    keys = np.c_[b["r"], b["t"], bank["player"], bank["helper"], bank["rival"]]
    _, rev, c = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    w = 1 / c[rev.ravel()]
    i = np.flatnonzero(mask)
    r, inv = np.unique(b["r"][i], return_inverse=True)
    weight = w[i] / np.bincount(inv, w[i])[inv]

    def reduce(v):
        out = np.zeros((len(r), v.shape[1]))
        np.add.at(out, inv, v[i] * weight[:, None])
        return out

    return r, reduce


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    _, _, a, h = labels(z, bank)
    gold = np.eye(10)[order(a, h)]
    with np.load(RAYS) as f:
        ix = align(f, z)[bank["ix"]]
        x = f["pose"][ix]
        age = f["age"][ix]
    p = eye(x)
    rows = []
    for role, src, dst, j, lag in [("helper", "helper", "rival", 4, h), ("rival", "rival", "player", 3, a)]:
        idx = np.arange(len(x))
        dist = np.linalg.norm(p[idx, bank[src]] - p[idx, bank[dst]], axis=1)
        masks = dict(
            close=dist < 400,
            mid=(dist >= 400) & (dist < 1000),
            far=dist >= 1000,
            newer=age <= 3,
            older=age > 3,
            all=dist >= 0,
        )
        for category, mask in masks.items():
            r, reduce = groups(b, bank, mask)
            actual = endpoints(gold)[:, j]
            for split in ("strict", "teams", "maps"):
                for name in ("base", "pair", "still"):
                    left = endpoints(bank[split + "_" + name])[:, j]
                    right = endpoints(bank[split + "_full"])[:, j]
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        role,
                        split,
                        category,
                        name + "_vs_full",
                        ["first"],
                        reduce(((actual - left) ** 2)[:, None]),
                        reduce(((actual - right) ** 2)[:, None]),
                    )
                pred = endpoints(bank[split + "_full"])[:, j]
                for cut in (0.5, 0.75):
                    use = mask & (pred >= cut)
                    i = np.flatnonzero(use)
                    rank = i[np.lexsort((-pred[i], b["t"][i], b["r"][i]))]
                    i = rank[np.unique(b["r"][rank], return_index=True)[1]]
                    if len(i) == 0:
                        continue
                    hits = i[actual[i] > 0]
                    rows.append(
                        dict(
                            panel="alert",
                            split=split,
                            scope=category,
                            design="full",
                            endpoint=role,
                            n=len(i),
                            eligible=len(r),
                            cut=cut,
                            hits=len(hits),
                            forecast=pred[i].mean(),
                            observed=actual[i].mean(),
                            lead=np.median(lag[hits]) / 64 if len(hits) else np.nan,
                            early_hits=(lag[hits] <= 8).sum(),
                            late_hits=(lag[hits] > 16).sum(),
                        )
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepathrange.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
