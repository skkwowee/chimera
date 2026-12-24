"""Retrospective replay budget. One pair per nonoverlapping wound episode."""

from functools import partial

import numpy as np
import pandas as pd
from crocoiteeuclaseaixwarning16 import OUT, audit, detail, main


def episodes(r, t, u, v):
    order = np.lexsort((v, u, t, r))
    start = np.r_[0, np.flatnonzero((np.diff(t[order]) != 0) | (np.diff(r[order]) != 0)) + 1]
    groups = []
    last = {}
    for h in np.split(order, start[1:]):
        a = h[0]
        if t[a] - last.get(r[a], -(10**9)) <= 128:
            continue
        last[r[a]] = t[a]
        groups.append(h)
    return groups


def review(records, d, k, lag, r, t, u, v, first, lead, y, pred):
    groups = episodes(r, t, u, v)
    ix = np.array([h[0] for h in groups])
    series = np.unique(d.iloc[r[ix]].series.to_numpy(), return_inverse=True)[1]
    rng = np.random.default_rng(117)
    draws = rng.multinomial(series.max() + 1, np.ones(series.max() + 1) / (series.max() + 1), size=2500)[:, series]
    positive = np.array([y[h].any() for h in groups])
    top = {name: np.array([h[np.argmax(p[h])] for h in groups]) for name, p in pred.items()}
    for scope, mask in dict(episodes=r[ix] >= 0, first=first[ix]).items():
        for fraction in (0.05, 0.1, 0.2):
            budget = max(1, round(mask.sum() * fraction))

            def select(name, mask=mask, budget=budget):
                idx = top[name]
                ranked = np.argsort(-pred[name][idx], kind="stable")
                chosen = ranked[mask[ranked]][:budget]
                return chosen, idx[chosen]

            ref, refidx = select("aim")
            for name in pred:
                chosen, idx = select(name)
                good = y[idx]
                delta = draws[:, chosen] @ good / np.maximum(1, draws[:, chosen].sum(1)) - draws[:, ref] @ y[
                    refidx
                ] / np.maximum(1, draws[:, ref].sum(1))
                lo, hi = np.quantile(delta, [0.025, 0.975])
                records.append(
                    dict(
                        split=k[:-1],
                        lag=lag,
                        scope=scope,
                        model=name,
                        fraction=fraction,
                        episodes=mask.sum(),
                        positives=positive[mask].sum(),
                        alerts=budget,
                        hits=good.sum(),
                        wrong_pair=sum(positive[chosen] & ~good),
                        mean=pred[name][idx].mean(),
                        precision=good.mean(),
                        lead=np.median(lead[idx][good]) if good.any() else np.nan,
                        vs_aim=good.mean() - y[refidx].mean(),
                        low=lo,
                        high=hi,
                    )
                )
    print(k, lag, len(groups), positive.sum(), flush=True)


if __name__ == "__main__":
    records = []
    main(partial(audit, detail=partial(detail, review=partial(review, records))))
    pd.DataFrame(records).to_csv(OUT / "crocoiteeuclaseaixepisode.csv", index=False, float_format="%.10f")
