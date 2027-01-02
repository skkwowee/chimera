"""Nested alert thresholds with one chronological call per round-victim."""

import numpy as np
import pandas as pd
from worldrelaypeekshotcross16 import OUT, cohort, logistic


def predict(z, early, y, masks):
    h = logistic(z[:, None, :], early[:, None], masks)[:, 0]
    second = logistic(z[:, None, :], y[:, None], [(tr & ~early, te) for tr, te in masks])[:, 0]
    return (1 - h) * second, (1 - h) * (1 - second)


def first(event, score, cut):
    # cohort is sorted by packed round, victim and tick.
    idx = np.flatnonzero(score >= cut)
    return idx[np.unique(event[idx], return_index=True)[1]]


def main():
    d, designs, event, any_death, lag, *_ = cohort()
    y = any_death & (lag >= 16)
    assert y.sum() == 1697
    pressure = designs["pressure"]
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    assert (teams.str.len() == 2).all()
    pair = teams.map(lambda v: "|".join(sorted(v))).to_numpy()
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        early = any_death & ~y
        assert np.all(np.sum([te for _, te in masks], axis=0) == 1)

        assert np.all(np.diff(event) >= 0)
        p, miss = predict(pressure, early, y, masks)
        costs = [0, 1, 2, 3]
        calls = {c: np.zeros(len(y), bool) for c in costs}
        for tr, te in masks:
            group = s[tr] % 3
            inner = [(group != k, group == k) for k in np.unique(group)]
            assert len(inner) >= 2
            a, b = predict(pressure[tr], early[tr], y[tr], inner)
            for c in costs:
                # One percent of training clocks after suppressing repeat calls.
                scores = a - c * b
                maxima = pd.Series(scores).groupby(event[tr]).max().to_numpy()
                cut = np.sort(maxima)[-round(0.01 * tr.sum())]
                idx = first(event[te], p[te] - c * miss[te], cut)
                calls[c][np.flatnonzero(te)[idx]] = True

        def utility(mask):
            return mask * (y.astype(float) - 2 * (~any_death))

        for c, m in calls.items():
            assert len(np.unique(event[m])) == m.sum()
            delta = utility(m) - utility(calls[0])
            boot = np.bincount(s, delta)[draws].sum(1)
            rows.append(
                dict(
                    split=name,
                    cost=c,
                    alerts=m.sum(),
                    timely=y[m].sum(),
                    late=early[m].sum(),
                    false=(~any_death[m]).sum(),
                    forecast=p[m].mean(),
                    precision=y[m].mean(),
                    coverage=y[m].sum() / len(np.unique(event[y])),
                    median_ms=np.median(lag[m & y]) * 1000 / 64,
                    utility2=utility(m).sum(),
                    lo=np.quantile(boot, 0.025),
                    hi=np.quantile(boot, 0.975),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshotpolicy16_scores.csv", index=False)


if __name__ == "__main__":
    main()
