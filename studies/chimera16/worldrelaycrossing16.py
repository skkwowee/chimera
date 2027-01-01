"""Chronological first alerts with thresholds learned from inner series folds."""

import numpy as np
import pandas as pd
from worldrelaywarning16 import OUT, fit, observations


def first(r, t, p, threshold):
    above = np.flatnonzero(p >= threshold)
    order = above[np.lexsort((-p[above], t[above]))]
    chosen = order[np.unique(r[order], return_index=True)[1]]
    c = np.zeros(len(p), bool)
    c[chosen] = True
    assert len(chosen) == np.unique(r[above]).size
    assert np.all(t[chosen] == pd.Series(t[above], index=r[above]).groupby(level=0).min().to_numpy())
    return c


def threshold(r, p, divisor):
    _, index = np.unique(r, return_inverse=True)
    peaks = np.full(index.max() + 1, -np.inf)
    np.maximum.at(peaks, index, p)
    k = round(len(peaks) / divisor)
    assert k > 0 and np.isfinite(peaks).all()
    return np.sort(peaks)[-k]


def false_cut(r, t, p, y):
    # Sweep candidate thresholds from high to low, tracking the earliest call in each round.
    budget = len(np.unique(r)) // 20
    seen = {}
    false = 0
    order = np.argsort(-p, kind="stable")
    for j, i in enumerate(order):
        prev = seen.get(r[i])
        if prev is None or t[i] < t[prev]:
            false += int(not y[i]) - int(prev is not None and not y[prev])
            seen[r[i]] = i
        if (j + 1 == len(order) or p[order[j + 1]] < p[i]) and false > budget:
            cut = np.nextafter(p[i], np.inf)
            assert (first(r, t, p, cut) & ~y).sum() <= budget
            return cut
    return p.min()


def evaluate(extension=None, reference="current", *, window=(16, 64), audit=None):
    assert first(
        np.array([1, 1, 2, 1, 2]), np.array([4, 2, 1, 2, 3]), np.array([0.9, 0.6, 0.1, 0.7, 0.2]), 0.5
    ).tolist() == [False, False, False, True, False]
    d, bank, lag, pair, _ = observations(range_grid=True, extension=extension)
    t = d.seconds.to_numpy()
    r = d.key.to_numpy()
    assert len(np.unique(np.c_[r, t], axis=0)) == len(r)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    start, end = window
    event = pair & (lag <= end)
    y = event & (lag >= start)
    keys, index, count = np.unique(r, return_inverse=True, return_counts=True)
    weights = 1 / count[index]
    possible = len(np.unique(r[y]))
    assert len(keys) == 1492 and (window != (16, 64) or possible == 127)
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(r[te], r[tr]).any()
            masks.append((tr, te))
        for name, x in bank.items():
            pred = fit(x, y, None, s, masks=masks, sample_weight=weights)
            calls = {v: np.zeros(len(d), bool) for v in [6, 21, 0]}
            for tr, te in masks:
                inner = fit(x[tr], y[tr], s[tr] % 4, s[tr], sample_weight=weights[tr])
                for v, c in calls.items():
                    cut = threshold(r[tr], inner, v) if v else false_cut(r[tr], t[tr], inner, y[tr])
                    c[te] = first(r[te], t[te], pred[te], cut)
            if name == reference:
                baseline = calls
                base_loss = (pred - y) ** 2
            bounds = {}
            if extension is not None or audit is not None:
                lo, hi = np.quantile(boot(weights * ((pred - y) ** 2 - base_loss)) / boot(weights), [0.025, 0.975])
                bounds = dict(brier_low=lo, brier_high=hi)
            for v, c in calls.items():
                assert c.sum() == np.unique(r[c]).size
                hit = c & y
                diff = hit.astype(int) - (baseline[v] & y)
                low, high = np.quantile(boot(diff), [0.025, 0.975])
                late = c & event & ~y
                wrong = c & (lag <= end) & ~pair
                early = c & (lag > end) & (lag < 10**12)
                quiet = c & (lag >= 10**12)
                assert np.array_equal(c, hit | late | wrong | early | quiet)
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        divisor=v,
                        policy="alert_fraction" if v else "five_false_per_100",
                        false100=100 * (c.sum() - hit.sum()) / len(keys),
                        brier=np.average((pred - y) ** 2, weights=weights),
                        calls=c.sum(),
                        expected=pred[c].sum(),
                        hits=hit.sum(),
                        half=sum(hit & (lag >= 32)),
                        lead=np.median(lag[hit]) if hit.any() else np.nan,
                        late=late.sum(),
                        wrong=wrong.sum(),
                        early=early.sum(),
                        quiet=quiet.sum(),
                        missed=possible - hit.sum(),
                        delta=diff.sum(),
                        low=low,
                        high=high,
                        **bounds,
                        **(audit(d, lag, c) if audit is not None else {}),
                    )
                )
    return pd.DataFrame(rows)


def run():
    df = evaluate()
    ref = pd.read_csv(OUT / "worldrelaybudget16_scores.csv")
    ref = ref[(ref.trigger == "range") & (ref.task == "timely")]
    cols = ["split", "model", "divisor"]
    np.testing.assert_allclose(df[df.divisor > 0].sort_values(cols).brier, ref.sort_values(cols).brier, atol=1e-7)
    print(df.to_string(index=False))
    df.to_csv(OUT / "worldrelaycrossing16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
