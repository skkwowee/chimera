"""Pooled first firearm damage between helpers and the threat. Development only."""

import numpy as np
import pandas as pd
from worldrelayhit16 import OUT, fit, observations


def main(project=None, prefix="worldrelayrace16", reference="cover"):
    sides = [observations(race=True, reverse=b, project=project) for b in (False, True)]
    d = pd.concat([s for s, _ in sides], ignore_index=True)
    opts = {k: np.vstack([x[k] for _, x in sides]) for k in sides[0][1]}
    a, b, stop = d[["help_tick", "counter_tick", "exit_tick"]].to_numpy().T
    assert ((a == 999) | (a < stop)).all() and ((b == 999) | (b < stop)).all()
    early = np.minimum.reduce([a, b, stop]) < 16
    first = (a < b) & (a <= 64)
    timely = first & ~early
    assert np.array_equal(timely, first & (a >= 16))
    print(
        d.assign(first=first, timely=timely, back=b < a, tie=(a == b) & (a <= 64), read=1)
        .groupby(["focal_t", "broken"])[["read", "first", "timely", "back", "tie"]]
        .sum(),
        flush=True,
    )
    groups = np.unique(d.key, return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    series = np.unique(d.series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
    den = np.bincount(series, weights=wt)[sample].sum(1)
    names = d.pair.str.split("|", regex=False)
    scores, calls = [], []
    for split, fold in [
        ("series", series % 5),
        ("maps", np.unique(d["map"], return_inverse=True)[1]),
        ("teams", np.unique(d.pair, return_inverse=True)[1]),
    ]:
        masks = []
        for val in np.unique(fold):
            te = fold == val
            tr = ~np.isin(series, series[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for task, y in [("first", first), ("timely", timely)]:
            pred = {k: fit(x, y.astype(float), None, series, masks=masks, sample_weight=wt) for k, x in opts.items()}
            rate = np.zeros(len(d))
            for tr, te in masks:
                rate[te] = np.average(y[tr], weights=wt[tr])
            pred["rate"] = rate
            if task == "timely":
                x = opts["cover"]
                p = fit(x, early.astype(float), None, series, masks=masks, sample_weight=wt)
                q = fit(
                    x, y.astype(float), None, series, masks=[(tr & ~early, te) for tr, te in masks], sample_weight=wt
                )
                pred["staged"] = (1 - p) * q
            loss = (pred[reference] - y) ** 2
            for name, prob in pred.items():
                assert np.isfinite(prob).all()
                ref = (prob - y) ** 2
                delta = np.bincount(series, weights=wt * (loss - ref))
                low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
                meta = dict(split=split, task=task, model=name, n=len(y), positive=y.sum())
                scores.append(
                    dict(
                        **meta,
                        brier=np.average(ref, weights=wt),
                        **{f"{reference}_minus_model": np.average(loss - ref, weights=wt)},
                        low=low,
                        high=high,
                    )
                )
                order = np.lexsort((-prob, d.stamp.to_numpy()))
                for cutoff in (0.1, 0.2):
                    sel = order[prob[order] >= cutoff]
                    sel = sel[np.unique(groups[sel], return_index=True)[1]]
                    hits = sel[y[sel]]
                    calls.append(
                        dict(
                            **meta,
                            cutoff=cutoff,
                            alerts=len(sel),
                            correct=len(hits),
                            errors=len(sel) - len(hits),
                            expected=prob[sel].sum(),
                            positive_rounds=len(np.unique(groups[y])),
                            timely_hits=timely[hits].sum(),
                            median_seconds=np.median(a[hits]) / 64 if len(hits) else np.nan,
                        )
                    )
    for k, rows in [("scores", scores), ("calls", calls)]:
        pd.DataFrame(rows).to_csv(OUT / f"{prefix}_{k}.csv", index=False)


if __name__ == "__main__":
    main()
