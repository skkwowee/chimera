"""Conditional responder diagnostic given a particular first hit. Never use realized roles for winner prediction."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtunedwin16 import OUT, compare, grid
from worlddata16 import panel
from worldedges16 import labels


def main():
    d, r, splits, arrays = panel()
    x, h, e, live = arrays[:4]
    records = []
    truth = labels(r, live, records)
    rows = []
    for i, delay, a, b, helped, traded in records:
        mates = np.flatnonzero(live[i] & (np.arange(10) // 5 == b // 5) & (np.arange(10) != b))
        assert set(helped).issubset(mates) and set(traded).issubset(mates)
        for u, w in zip(mates, np.roll(mates, 1), strict=True):
            rows.append([i, delay, a, b, u, w, len(mates), u in helped, u in traded])
    i, delay, a, b, u, w, count, helped, traded = np.array(rows).T
    edge = a * 5 + b % 5
    for target, k in [(helped, 1), (traded, 3)]:
        np.testing.assert_array_equal(np.bincount(i, target)[i] > 0, truth[i, edge, k] > 0)
    y = np.c_[helped, traded]
    pair = np.c_[x[i, a, 1:3], x[i, b, 2], count, e[i, a, b, 1:7], x[i, a, 8], x[i, b, 8]]

    def personal(slot):
        return np.c_[x[i, slot, 2], x[i, slot, 8], x[i, slot, 7], e[i, slot, a, 1:8], e[i, slot, b, 1]]

    def motion(slot):
        return np.c_[np.linalg.norm(h[i, slot, 8:11], axis=1), h[i, slot, 11:16], h[i, slot, 6:8]]

    context = np.c_[pair, personal(u)]
    space = np.c_[
        pair, x[i, u, 2], x[i, u, 8], x[i, u, 7], e[i, u, a, 1], e[i, u, a, 4:6], e[i, u, a, 7], e[i, u, b, 1]
    ]
    designs = dict(
        space=space,
        pair=pair,
        context=context,
        full=np.c_[context, motion(u)],
        wrong=np.c_[pair, personal(w), motion(w)],
        wrong_history=np.c_[context, motion(w)],
    )
    groups = dict(all=i >= 0, choice=count >= 2, early=(delay <= 64) & (count >= 2), later=(delay > 64) & (count >= 2))
    counts = []
    for k, m in groups.items():
        counts.append([k, len(np.unique(r[i[m]])), len(np.unique(i[m])), m.sum(), helped[m].sum(), traded[m].sum()])
    print(counts, flush=True)
    report = []
    for split, (tr, te) in splits.items():
        weights = tr[:, i] / count / np.bincount(r[np.unique(i)])[r[i]]
        assert not tr[te[i], i].any()
        errors = {}
        for name, z in designs.items():
            pen = np.full((len(tr), z.shape[1] + 1), 8.0)
            pred = np.stack([grid(z, t * 0.998 + 0.001, weights, pen)[te[i], np.arange(len(i))] for t in y.T], 1)
            errors[name] = (pred - y) ** 2
        for tag, m in groups.items():
            compare(
                report,
                d,
                r[i],
                m,
                128,
                tag,
                split,
                errors,
                [
                    ("context", "space"),
                    ("context", "pair"),
                    ("full", "context"),
                    ("full", "wrong"),
                    ("full", "wrong_history"),
                ],
                ["help", "trade"],
            )
    pd.DataFrame(report).to_csv(OUT / "worldhelper16.csv", index=False, float_format="%.10f")
    cols = ["scope", "rounds", "reads", "triples", "support", "trades"]
    pd.DataFrame(counts, columns=cols).to_csv(OUT / "worldhelpercounts16.csv", index=False)


if __name__ == "__main__":
    main()
