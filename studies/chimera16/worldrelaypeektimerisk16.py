"""Forecast delayed initial damage by separating timing and direction."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekcues16 import cues
from worldrelaypeekjointfocus16 import OUT, inputs, labels, logistic


def conditional(x, y, masks, eligible):
    # Restrict fitting only. Score every outer-test candidate from opening inputs.
    subsets = [((tr[:, None] & eligible).ravel(), np.repeat(te, x.shape[1])) for tr, te in masks]
    return logistic(x.reshape(-1, 1, x.shape[-1]), y.reshape(-1, 1), subsets).reshape(y.shape)


def main():
    d, _, s, teams, pair, _, features, i, j = inputs()
    r = np.arange(len(d))[:, None]
    stamp, _, _ = labels(d, i, j)
    lookup = np.full((len(d), 10, 10), -1)
    lookup[r, i, j] = np.arange(40)
    rev = lookup[r, j, i]
    assert (rev >= 0).all() and (rev[r, rev] == np.arange(40)).all()
    other = stamp[r, rev]
    first = np.minimum(stamp, other)
    early = first < 32
    tie = (stamp == other) & (first <= 64)
    late = (first >= 32) & (first <= 64) & ~tie
    forward = stamp < other
    y = late & forward
    bank, shot, _ = cues(d, i, j, features["access"], emit=True)
    fresh = bank["full"][:, :40, -6:-4].sum(2) == 0
    silent = fresh & (shot[r, i] == 0) & (shot[r, j] == 0)
    assert (fresh & y).sum() == 347
    s = np.unique(s, return_inverse=True)[1]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    rows = []
    calls = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        for key in ["base", "full", "swap"]:
            x = bank[key][:, :40]

            def sym(p, rev=rev):
                return (p + p[r, rev]) / 2

            survive = 1 - sym(logistic(x, early, masks))
            timing = survive * sym(conditional(x, late, masks, ~early))
            direction = conditional(x, forward, masks, late)
            share = (direction + 1 - direction[r, rev]) / 2
            split = timing * share
            np.testing.assert_allclose(split + split[r, rev], timing)
            models = dict(
                direct=logistic(x, y, masks), survival=survive * conditional(x, y, masks, ~early), split=split
            )
            for model, p in models.items():
                loss = np.where(y, -np.log(p), -np.log1p(-p))
                if model == "direct":
                    ref = loss
                delta = ((loss - ref) * fresh).sum(1)
                boot = np.bincount(s, weights=delta)[draws].sum(1) / np.bincount(s, weights=fresh.sum(1))[draws].sum(1)
                rows.append(
                    dict(
                        split=name,
                        features=key,
                        model=model,
                        expected=p[fresh].sum(),
                        logloss=loss[fresh].mean(),
                        brier=((p - y) ** 2)[fresh].mean(),
                        delta=delta.sum() / fresh.sum(),
                        low=np.quantile(boot, 0.025),
                        high=np.quantile(boot, 0.975),
                    )
                )
                for group, mask in [("fresh", fresh), ("silent", silent)]:
                    scores = np.where(mask, p, -1)
                    u = np.argsort(-scores.max(1))[:50]
                    v = scores[u].argmax(1)
                    assert mask[u, v].all()
                    ok = y[u, v]
                    causes = [m[u, v].sum() for m in (early, late & ~forward, tie & ~early, first > 64)]
                    assert sum(causes) + ok.sum() == 50
                    calls.append(
                        dict(
                            split=name,
                            features=key,
                            model=model,
                            group=group,
                            correct=ok.sum(),
                            false=50 - ok.sum(),
                            early=causes[0],
                            reverse=causes[1],
                            tie=causes[2],
                            absent=causes[3],
                            mean_prob=p[u, v].mean(),
                            coverage=ok.sum() / (y & mask).any(1).sum(),
                            median_ms=np.median(stamp[u, v][ok]) * 1000 / 64 if ok.any() else np.nan,
                        )
                    )
    results = pd.DataFrame(rows)
    calls = pd.DataFrame(calls)
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekfreshlead16_scores.csv")
    np.testing.assert_allclose(
        results.query("model=='direct'").logloss,
        old.query("task=='delayed' and group=='fresh' and model!='damage'").logloss,
        atol=1e-10,
    )
    print(results.query("features=='full'").to_string(index=False))
    print(calls.query("features=='full' and group=='fresh'").to_string(index=False))
    results.to_csv(OUT / "worldrelaypeektimerisk16_scores.csv", index=False)
    calls.to_csv(OUT / "worldrelaypeektimerisk16_calls.csv", index=False)


if __name__ == "__main__":
    main()
