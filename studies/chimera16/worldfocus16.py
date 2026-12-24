"""Forecast concentrated damage from different shooters. Development only."""

import numpy as np
import pandas as pd
from worldoverlap16 import OUT, align, compare, design, development, expit, fit, inputs


def labels(g, i, ids):
    s, v, tick, r = ids
    d = development()[0]
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    y = np.zeros((len(g), 10, 10), bool)
    for h, id0 in enumerate(key):
        lo, hi = np.searchsorted(log[:, 0], [id0, id0 + 1])
        _, stamp, a, b, gun, kind, amount = log[lo:hi].T
        dt = stamp - tick[h]
        hit = (
            (dt > 0) & (dt <= 128) & (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (gun == 1) & (kind == 0) & (amount > 0)
        )
        y[h, a[hit], b[hit]] = True
    assert y[i, s, v].sum() == y.sum()
    return y


def binary(x, truth, i, tr, test):
    p = np.zeros(len(i))
    for l in range(0, len(tr), 4):
        part = slice(l, l + 4)
        w = fit(x, truth, np.arange(len(i)), tr[part][:, i].astype(float), True, pen=35)
        for b, q in zip(w, test[part], strict=True):
            p[q[i]] = expit(x[q[i]] @ b)
    return p


def main():
    meta, g, folds, i, role, y, models, ctx, win, _, lag = inputs()
    _, rev, paths = align(g, i, y, lag)
    ids, bank = design(g, i, rev, paths, models)
    s, v = ids[:2]
    hit = labels(g, i, ids)
    multi = hit.sum(1) >= 2
    print(hit.sum(), multi.sum(), multi.any(1).sum(), flush=True)
    rows = []
    stats = []
    for split, (tr, test) in folds.items():
        use = test.any(0)
        scores = {}
        for name in ["pair", "cross", "misalign", "alternate", "cue"]:
            x = models["cue"] if name == "cue" else bank[name]
            raw = binary(x, hit[i, s, v], i, tr, test)
            p = np.zeros_like(hit, float)
            p[i, s, v] = raw
            zero = (1 - p).prod(1)
            one = zero * (p / (1 - p).clip(min=1e-10)).sum(1)
            many = (1 - zero - one).clip(0, 1)

            def score(a):
                return (a * a).reshape(len(g), -1).sum(1)

            scores[name] = np.c_[score(p - hit), score((1 - zero) - hit.any(1)), score(many - multi)]
            top = np.argsort(-many[use].ravel(), kind="stable")[:50]
            stats.append(
                dict(
                    split=split,
                    model=name,
                    rounds=use.sum(),
                    targets=multi[use].sum(),
                    expected=many[use].sum(),
                    top50=multi[use].ravel()[top].sum(),
                    expected50=many[use].ravel()[top].sum(),
                )
            )
        compare(
            rows,
            meta,
            g,
            use,
            128,
            "damage",
            split,
            scores,
            [("pair", "cue"), ("cross", "pair"), ("cross", "misalign"), ("alternate", "pair")],
            ["edges", "target", "multiple"],
        )
        print(split, flush=True)
    for key, table in [("scores", rows), ("alerts", stats)]:
        pd.DataFrame(table).to_csv(OUT / f"worldfocus16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
