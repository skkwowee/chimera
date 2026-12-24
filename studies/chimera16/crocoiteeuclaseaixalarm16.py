"""Development only. Decompose exposure and audit first-hit alerts at fixed thresholds."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixrescue16 import OUT, compare, fit, folds, main


def audit(b, d, src, n, a, i, j, live, motion, pooled):
    r = a["r"][i]
    tick = a["tick"][i]
    delay = a["lost"][i, j]
    y = delay <= 128
    count = (live & (np.arange(10) // 5 != j[:, None] // 5)).sum(1)
    earliest = np.full(r.max() + 1, 10**9)
    np.minimum.at(earliest, r, tick)
    first = tick == earliest[r]
    assert len(np.unique(np.stack([r[first], j[first]], 1), axis=0)) == first.sum()
    near, clear, focus, aim, back = pooled.T
    state = np.c_[motion, count]
    designs = dict(
        motion=motion,
        count=state,
        near=np.c_[state, near],
        clear=np.c_[state, clear],
        view=np.c_[state, near, clear],
        own=np.c_[state, near, clear, focus, aim],
        enemy=np.c_[state, near, clear, back],
        full=np.c_[state, pooled],
        original=np.c_[motion, pooled],
    )
    index = dict(zip(n["r"], src, strict=True))
    rows = []
    alerts = []
    for k, tr, te in folds(b, np.array([index[rid] for rid in r])):
        assert not tr[te, np.arange(len(i))].any()
        w = tr.astype("f") / np.bincount(r)[r].astype("f")
        pred = {tag: fit(x, y, w, te) for tag, x in designs.items()}
        vals = {tag: ((p - y) ** 2)[:, None] for tag, p in pred.items()}
        for scope, take in dict(all=i >= 0, first=first).items():
            compare(
                rows,
                d,
                r,
                take,
                0,
                scope,
                k[:-1],
                vals,
                [
                    ("original", "motion"),
                    ("count", "motion"),
                    ("near", "count"),
                    ("clear", "count"),
                    ("view", "near"),
                    ("view", "clear"),
                    ("own", "view"),
                    ("enemy", "view"),
                    ("full", "view"),
                    ("full", "enemy"),
                    ("full", "own"),
                    ("full", "motion"),
                ],
                ["death"],
            )
            for tag in ["motion", "view", "full", "original"]:
                p = pred[tag]
                for cut in (0, 0.1, 0.2, 0.3, 0.5):
                    flag = take & (p >= cut)
                    hit = flag & y
                    if not flag.any():
                        continue
                    alerts.append(
                        dict(
                            split=k[:-1],
                            scope=scope,
                            model=tag,
                            cut=cut,
                            eligible=take.sum(),
                            deaths=y[take].sum(),
                            alerts=flag.sum(),
                            hits=hit.sum(),
                            mean=p[flag].mean(),
                            observed=y[flag].mean(),
                            median_ticks=np.median(delay[hit]) if hit.any() else np.nan,
                        )
                    )
                if k == "strict_" and scope == "first" and tag == "original":
                    for mask in (take & y, take & ~y):
                        h = np.argmax(np.where(mask, p, -1))
                        print("example", r[h], tick[h], j[h], p[h], delay[h])
    print("first", first.sum(), y[first].sum())
    for name, records in [("alarm", rows), ("rates", alerts)]:
        pd.DataFrame(records).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main(audit)
