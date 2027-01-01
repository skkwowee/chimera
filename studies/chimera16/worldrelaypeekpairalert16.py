"""Opening-only pair alerts at false alarm budgets learned within training series."""

import numpy as np
import pandas as pd
from worldrelaypeektimerisk16 import OUT, conditional, cues, inputs, labels, logistic


def threshold(score, correct, budget):
    # Strict cutoff. Exclude the first false call beyond budget and all ties.
    count = int(len(score) * budget / 100)
    misses = np.sort(score[~correct])[::-1]
    cut = misses[count] if count < len(misses) else 0
    assert ((score > cut) & ~correct).sum() <= count
    return cut


def summarize(s, draws, p, truth, stamp, active):
    def totals(v):
        return np.bincount(s, weights=v)[draws].sum(1)

    def ci(x, y):
        return np.quantile(x[y > 0] / y[y > 0], [0.025, 0.975]) if (y > 0).any() else [np.nan, np.nan]

    u = np.arange(len(s))
    v = p.argmax(1)
    correct = active & truth[u, v]
    false = active & ~truth[u, v]
    n = totals(active)
    low, high = ci(totals(correct), n)
    lo, hi = ci(100 * totals(false), totals(np.ones(len(s))))
    return dict(
        openings=len(s),
        positive=truth.any(1).sum(),
        calls=active.sum(),
        correct=correct.sum(),
        false=false.sum(),
        false100=100 * false.mean(),
        fa_low=lo,
        fa_high=hi,
        precision=correct.sum() / active.sum() if active.any() else np.nan,
        low=low,
        high=high,
        undefined=(n == 0).mean(),
        hit_series=len(np.unique(s[correct])),
        mean_prob=p[u, v][active].mean() if active.any() else np.nan,
        coverage=correct.sum() / truth.any(1).sum(),
        early=sum(false & (stamp[u, v] < 32)),
        absent=sum(false & (stamp[u, v] > 64)),
        median_ms=np.median(stamp[u, v][correct]) * 1000 / 64 if correct.any() else np.nan,
    )


def main():
    d, _, s, teams, pair, _, features, i, j = inputs()
    r = np.arange(len(d))[:, None]
    stamp, _, _ = labels(d, i, j)
    lookup = np.full((len(d), 10, 10), -1)
    lookup[r, i, j] = np.arange(40)
    rev = lookup[r, j, i]
    assert (rev >= 0).all()
    first = np.minimum(stamp, stamp[r, rev])
    early = first < 32
    late = (first >= 32) & (first <= 64)
    bank = cues(d, i, j, features["access"])
    x = bank["full"][:, :40]
    fresh = x[:, :, -6:-4].sum(2) == 0
    eligible = fresh & (i < j)
    assert eligible.any(1).all() and eligible.sum() == 34774
    truth = late & eligible
    s = np.unique(s, return_inverse=True)[1]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    rows = []
    calls = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        probs = {key: np.zeros_like(first, dtype=float) for key in ["direct", "timing"]}
        fired = {(key, b): np.zeros(len(s), bool) for key in probs for b in [1, 3, 5]}
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            keep = te | tr
            train = tr[keep]
            test = te[keep]
            ids = s[keep]
            masks = [(train, test)]
            for k in np.unique(ids[train] % 3):
                masks.append((train & (ids % 3 != k), train & (ids % 3 == k)))
            assert all(a.any() and not np.isin(ids[a], ids[b]).any() for a, b in masks)
            assert np.all(sum(b.astype(int) for _, b in masks) == 1)

            def sym(p, idx=rev[keep]):
                return (p + p[np.arange(len(p))[:, None], idx]) / 2

            direct = sym(logistic(x[keep], late[keep], masks))
            survive = 1 - sym(logistic(x[keep], early[keep], masks))
            timing = survive * sym(conditional(x[keep], late[keep], masks, ~early[keep]))
            for key, p in [("direct", direct), ("timing", timing)]:
                p = np.where(eligible[keep], p, 0)
                probs[key][te] = p[test]
                score = p[train].max(1)
                correct = truth[tr][np.arange(tr.sum()), p[train].argmax(1)]
                for b in [1, 3, 5]:
                    cutoff = threshold(score, correct, b)
                    fired[key, b][te] = p[test].max(1) > cutoff
        for key, p in probs.items():
            loss = np.where(truth, -np.log(p.clip(min=1e-15)), -np.log1p(-p))
            if key == "direct":
                ref = loss
            change = (loss - ref).sum(1)
            boot = np.bincount(s, weights=change)[draws].sum(1) / np.bincount(s, weights=eligible.sum(1))[draws].sum(1)
            rows.append(
                dict(
                    split=name,
                    model=key,
                    n=eligible.sum(),
                    events=truth.sum(),
                    expected=p.sum(),
                    brier=((p - truth) ** 2)[eligible].mean(),
                    logloss=loss[eligible].mean(),
                    delta=change.sum() / eligible.sum(),
                    low=np.quantile(boot, 0.025),
                    high=np.quantile(boot, 0.975),
                )
            )
            for b in [1, 3, 5]:
                calls.append(
                    dict(split=name, model=key, budget=b, **summarize(s, draws, p, truth, first, fired[key, b]))
                )
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(calls).query("budget==3 or split=='series'").to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT / "worldrelaypeekpairalert16_scores.csv", index=False)
    pd.DataFrame(calls).to_csv(OUT / "worldrelaypeekpairalert16_calls.csv", index=False)


if __name__ == "__main__":
    main()
