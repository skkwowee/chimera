"""Offline equal-budget opening damage camera ranking, one clip per round."""

import numpy as np
import pandas as pd
from worldrelaywarning16 import OUT, fit, observations


def run(grid, divisor=6):
    d, bank, lag, pair, _ = observations(range_grid=grid)
    r = d.key.to_numpy() if grid else np.arange(len(d))
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    event = pair & (lag <= 64)
    timely = event & (lag >= 16)
    print("rounds, possible, timely", *[np.unique(a).size for a in [r, r[event], r[timely]]])
    _, index, count = np.unique(r, return_inverse=True, return_counts=True)
    weights = 1 / count[index]
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    def rank(p, masks):
        chosen = np.zeros(len(p), bool)
        for _, te in masks:
            ids = np.flatnonzero(te)
            order = ids[np.lexsort((ids, -p[ids]))]
            first = np.sort(np.unique(r[order], return_index=True)[1])
            chosen[order[first[: round(len(first) / divisor)]]] = True
        assert chosen.sum() == np.unique(r[chosen]).size
        return chosen

    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for task, y in [("pair", event), ("timely", timely)]:
            preds = {m: fit(x, y, None, s, masks=masks, sample_weight=weights) for m, x in bank.items()}
            calls = {m: rank(p, masks) for m, p in preds.items()}
            assert len(set(c.sum() for c in calls.values())) == 1
            for m, p in preds.items():
                c = calls[m]
                hit = c & event
                delta = (c & timely).astype(int) - (calls["current"] & timely)
                low, high = np.quantile(boot(delta), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=m,
                        brier=np.average((p - y) ** 2, weights=weights),
                        calls=c.sum(),
                        expected=p[c].sum(),
                        hits=hit.sum(),
                        early=sum(hit & (lag >= 16)),
                        half=sum(hit & (lag >= 32)),
                        lead=np.median(lag[hit]) if hit.any() else np.nan,
                        early_delta=delta.sum(),
                        low=low,
                        high=high,
                    )
                )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    return df.assign(divisor=divisor, trigger="range" if grid else "either")


if __name__ == "__main__":
    pd.concat([run(False), run(True), run(True, 21)]).to_csv(
        OUT / "worldrelaybudget16_scores.csv", index=False, float_format="%.8f"
    )
