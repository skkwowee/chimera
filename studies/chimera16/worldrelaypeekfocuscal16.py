"""Nested development calibration of shared-target probabilities."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekjointfocus16 import OUT, inputs, labels, logistic


def main():
    d, _, s, teams, pair, _, features, i, j = inputs()
    r = np.arange(len(d))[:, None]
    stamp, l, h = labels(d, i, j)
    first = np.minimum(stamp[r, l], stamp[r, h])
    second = np.maximum(stamp[r, l], stamp[r, h])
    y = second <= 64
    z = features["access"][:, :40]
    hp = z[r, l, 14]
    np.testing.assert_array_equal(hp, z[r, h, 14])
    assert (hp > 0).all() and (hp <= 1).all()
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    death = np.full((len(d), 10), 999)
    for u, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, t, _, v, _, kind, _ = log[lo:hi].T
        dt = t - row.tick
        ok = (dt > 0) & (dt <= 64) & (kind == 1) & (v >= 0) & (v < 10)
        np.minimum.at(death[u], v[ok], dt[ok])
    died = death[r, j[r, l]]
    assert (died >= second)[y].all()
    s = np.unique(s, return_inverse=True)[1]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def interval(v):
        vals = np.bincount(s, weights=v.mean(1))[draws].sum(1) / np.bincount(s)[draws].sum(1)
        return np.quantile(vals, [0.025, 0.975])

    rows = []
    calls = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        bank = {key: np.zeros_like(hp) for key in ["product", "logit", "beta", "health"]}
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            keep = tr | te
            train = tr[keep]
            test = te[keep]
            ids = s[keep] % 3
            masks = [(train, test)]
            for g in np.unique(ids[train]):
                inner = train & (ids != g)
                held = train & (ids == g)
                assert inner.any() and not np.isin(s[keep][inner], s[keep][held]).any()
                masks.append((inner, held))
            p = logistic(z[keep], stamp[keep] <= 64, masks)
            idx = np.arange(len(p))[:, None]
            raw = p[idx, l[keep]] * p[idx, h[keep]]
            bank["product"][te] = raw[test]
            a, b = np.log(raw), -np.log1p(-raw)
            for key, cols in [("logit", [a + b]), ("beta", [a, b]), ("health", [a, b, hp[keep]])]:
                x = np.stack([np.ones_like(a), *cols], 2)
                bank[key][te] = logistic(x, y[keep], [(train, np.ones_like(train))])[test]
        for key, prob in bank.items():
            assert ((prob > 0) & (prob < 1)).all()
            loss = np.where(y, -np.log(prob), -np.log1p(-prob))
            err = (prob - y) ** 2
            if key == "product":
                ref = loss
                orig = err
                top = np.argsort(-prob.max(1))[:50]
                pick = prob[top].argmax(1)
            lo, hi = interval(loss - ref)
            low, high = interval(err - orig)
            rows.append(
                dict(
                    split=name,
                    model=key,
                    expected=prob.sum(),
                    logloss=loss.mean(),
                    delta=(loss - ref).mean(),
                    lo=lo,
                    hi=hi,
                    brier=err.mean(),
                    brier_delta=(err - orig).mean(),
                    low=low,
                    high=high,
                )
            )
            for cohort in ["fixed", "reranked"]:
                u = top if cohort == "fixed" else np.argsort(-prob.max(1))[:50]
                v = pick if cohort == "fixed" else prob[u].argmax(1)
                ok = y[u, v]
                miss = ~ok
                dead = died[u, v] <= 64
                one = first[u, v] <= 64
                calls.append(
                    dict(
                        split=name,
                        model=key,
                        cohort=cohort,
                        mean=prob[u, v].mean(),
                        correct=ok.sum(),
                        false=miss.sum(),
                        coverage=ok.sum() / y.any(1).sum(),
                        second_ms=np.median(second[u, v][ok]) * 1000 / 64,
                        miss_dead=sum(miss & dead),
                        miss_one=sum(miss & one),
                        miss_one_dead=sum(miss & one & dead),
                        miss_first_tick_death=sum(miss & one & (died[u, v] == first[u, v])),
                        miss_low_hp=sum(miss & (hp[u, v] <= 0.5)),
                    )
                )
    scores = pd.DataFrame(rows)
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekjointfocus16_scores.csv")
    np.testing.assert_allclose(
        scores.query("model=='product'").logloss, old.query("model=='product'").logloss, atol=1e-10
    )
    print(scores.to_string(index=False))
    print(pd.DataFrame(calls).query("split=='series'").to_string(index=False))
    scores.to_csv(OUT / "worldrelaypeekfocuscal16_scores.csv", index=False)
    pd.DataFrame(calls).to_csv(OUT / "worldrelaypeekfocuscal16_calls.csv", index=False)


if __name__ == "__main__":
    main()
