"""At a sampled injury, will any teammate hit the shooter in the next half second?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from impactgroup16 import features
from impacthelper16 import candidates
from order16 import interval, weights
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def fit(x, y, a, b, c=0.01):
    sc = StandardScaler()
    model = LogisticRegression(C=c, max_iter=500).fit(sc.fit_transform(x[a]), y[a])
    assert model.n_iter_.max() < 500
    return model.predict_proba(sc.transform(x[b]))[:, 1]


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, idx, k, x, hit, lag, prior = candidates(d, h)
    seen = r < n
    count = seen.sum()
    z = features(d, h, r, j, idx, k)
    cache = np.load(OUT / "retaliate-local.npz")
    ans = cache["answer"][r, j]
    ally = (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    active = (ally & (ans[..., 3:5].any(2) | ans[..., 6:].any(2))).any(1)
    first = np.full(len(r), 33)
    np.minimum.at(first, idx[hit], lag[hit])
    y = first <= 32
    present = np.bincount(idx, minlength=len(r)) > 0
    assert y[seen].sum() == 102 and count == 1594 and not y[~present].any()
    raw = np.zeros((len(r), x["prior"].shape[1]))
    np.maximum.at(raw, idx, x["prior"])
    rows = []
    calls = []
    for split in ("teams", "maps"):
        check = np.load(OUT / f"impacthelper-{split}-local.npz")["full"]
        coarse = np.zeros(count)
        np.maximum.at(coarse, idx[seen[idx]], np.load(OUT / f"impacthelper-{split}-local.npz")["coarse"])
        pred = {}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(r, tr) & present)
            b = np.flatnonzero(np.isin(r, te) & present)
            if not len(b):
                continue
            g = pd.factorize(d.series.iloc[r[a]], sort=True)[0] % 3
            p = np.zeros((len(r), 10))
            for train, test in [(a[g != i], a[g == i]) for i in range(3)] + [(a, b)]:
                assert not set(d.series.iloc[r[train]]) & set(d.series.iloc[r[test]])
                trainids = np.flatnonzero(np.isin(idx, train))
                testids = np.flatnonzero(np.isin(idx, test))
                prob = fit(x["full"], hit, trainids, testids)
                if test is b:
                    np.testing.assert_allclose(prob, check[testids])
                p[idx[testids], k[testids]] = prob
            top = p.max(1)
            union = 1 - (1 - p).prod(1)
            variants = dict(
                sight=np.c_[raw, z["team"][:, [1, 2, 8, 11]]], prior=raw, **{key: np.c_[raw, v] for key, v in z.items()}
            )
            forecasts = dict(constant=np.full(len(b), y[a].mean()), top=top[b], union=union[b])
            forecasts["coarse"] = coarse[b]
            for key, v in variants.items():
                forecasts[key] = fit(v, y, a, b)
            for key, v in dict(cal_top=top, cal_union=union).items():
                forecasts[key] = fit(logit(v.clip(1e-6, 1 - 1e-6))[:, None], y, a, b, 1)
            for key, v in forecasts.items():
                dst = pred.setdefault(key, np.where(present[seen], np.nan, 0.0))
                assert np.isnan(dst[b]).all()
                dst[b] = v
        assert all(np.isfinite(v).all() for v in pred.values())
        np.savez(OUT / f"impactoccur-{split}-local.npz", r=r[seen], j=j[seen], **pred)
        for scope, mask in dict(
            all=seen,
            quiet=seen & ~active,
            active=seen & active,
            multiple=seen & (np.bincount(idx, minlength=len(r)) >= 2),
        ).items():
            take = np.flatnonzero(mask)
            f = d.iloc[r[take]].reset_index(drop=True)
            w = weights(f)
            truth = y[take]
            for key, ctrl in [
                ("prior", "constant"),
                ("top", "sight"),
                ("top", "coarse"),
                ("sight", "prior"),
                ("top", "prior"),
                ("union", "top"),
                ("cal_top", "top"),
                ("cal_union", "cal_top"),
                ("actual", "team"),
                ("actual", "wrong"),
                ("actual", "prior"),
                ("actual", "cal_top"),
            ]:
                p, q = pred[key][take], pred[ctrl][take]
                loss = (p - truth) ** 2
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=key,
                        control=ctrl,
                        n=len(w),
                        hits=truth.sum(),
                        rate=w @ truth,
                        mean=w @ p,
                        brier=w @ loss,
                        **interval(f, w, (q - truth) ** 2 - loss),
                    )
                )
            for key, score in pred.items():
                for threshold in (0.1, 0.2, 0.3):
                    chosen = take[score[take] >= threshold]
                    if not len(chosen):
                        continue
                    times = first[chosen[y[chosen]]]
                    calls.append(
                        dict(
                            split=split,
                            scope=scope,
                            model=key,
                            threshold=threshold,
                            calls=len(chosen),
                            hits=len(times),
                            false_alerts=len(chosen) - len(times),
                            delayed=(times >= 16).sum(),
                            mean=score[chosen].mean(),
                            precision=y[chosen].mean(),
                            median_seconds=np.median(times) / 64 if times.size else np.nan,
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "impactoccur.csv", index=False)
    pd.DataFrame(calls).to_csv(OUT / "impactoccurcalls.csv", index=False)
    print(out.query("scope=='all'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
