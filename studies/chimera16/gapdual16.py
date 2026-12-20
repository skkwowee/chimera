"""Predict firearm damage in either direction for every opposing pair.
Train on all quiet windows. Compare fixed spectator alerts with each
model's first threshold crossing per round, including early round ends.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapname16 import dataset
from history16 import OUT, folds, load_forecasts
from impactoccur16 import fit


def design():
    d, _, r, shot, _, _, _, e, i, j, aim, near, f, _ = dataset()
    use = i < 5
    e, i, j = e[use], i[use], j[use]
    assert (j >= 5).all()

    def symmetric(a, b):
        return np.c_[np.minimum(a, b), np.maximum(a, b)]

    x = f["state"][use]
    state = np.c_[x[:, 0], symmetric(x[:, 2:10], x[:, 11:19])]
    assert state.shape[1] == 17
    models = dict(state=state)
    for key in ("forward", "reverse"):
        extra = f[key][use, 19:]
        models[key] = np.c_[state, symmetric(extra[:, :6], extra[:, 6:])]
    g = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
    g = np.where((g > 0) & (g <= 192), g, 193)
    delay = np.minimum(g[e, i, j], g[e, j, i])
    reciprocal = np.maximum(g[e, i, j], g[e, j, i]) <= 192
    return d, r, e, i, j, models, delay, reciprocal, shot.min(1)


def main(estimator=fit, profile="gapdual"):
    d, r, e, i, j, models, delay, both, shot = design()
    y = delay <= 192
    test = r < len(load_forecasts()[0])
    assert test.sum() == 8854 and np.array_equal(test, np.arange(len(r)) < 8854)
    frame = d.iloc[r[test]]
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = frame.seconds.to_numpy()
    series = pd.factorize(frame.series)[0]
    n = series.max() + 1
    w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
    start = np.r_[0, np.cumsum(np.bincount(e))[:-1]]
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gaplatent-{split}-local.npz")
        fixed = np.searchsorted(r, z["r"])
        np.testing.assert_array_equal(r[fixed], z["r"])
        pred = {key: np.full(len(e), np.nan) for key in models}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(r, tr)[e], np.isin(r, te)[e]
            if not b.any():
                continue
            assert not set(d.series.iloc[r[e[a]]]) & set(d.series.iloc[r[e[b]]])
            for key, x in models.items():
                assert np.isnan(pred[key][b]).all()
                pred[key][b] = estimator(x, y, a, b)
        np.savez(
            OUT / f"{profile}-{split}-local.npz",
            r=r[test],
            e=e[test[e]],
            i=i[test[e]],
            j=j[test[e]],
            **{k: v[test[e]] for k, v in pred.items()},
        )
        for key, p in pred.items():
            assert np.isfinite(p[test[e]]).all()
            # Ties break by roster slot, independent of the outcome.
            idx = np.lexsort((j, i, -p, e))[start[test]]
            assert np.array_equal(e[idx], np.arange(test.sum()))
            if key == "state":
                ref = idx
            err = (p[test[e]] - y[test[e]]) ** 2
            diff = (pred["state"][test[e]] - y[test[e]]) ** 2 - err
            group = series[e[test[e]]]
            gain = w @ np.bincount(group, diff) / (w @ np.bincount(group))
            for level in (0, 0.2, 0.3, 0.4, 0.5):
                calls = fixed if level == 0 else choose(rd, sec, p[idx] >= level)
                if not len(calls):
                    continue
                pick = idx[calls]
                good = pick[y[pick]]
                delta = y[pick].astype(int) - y[ref[calls]]
                boot = (
                    w @ np.bincount(series[calls], delta, minlength=n) / (w @ np.bincount(series[calls], minlength=n))
                )
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        policy="fixed" if not level else str(level),
                        pairs=len(err),
                        brier=err.mean(),
                        gain=diff.mean(),
                        low=np.quantile(gain, 0.025),
                        high=np.quantile(gain, 0.975),
                        calls=len(calls),
                        coverage=len(calls) / len(np.unique(rd)),
                        hits=len(good),
                        false=len(calls) - len(good),
                        reciprocal=both[good].sum(),
                        timely=(shot[e[good]] >= 32).sum(),
                        precision=y[pick].mean(),
                        score=p[pick].mean(),
                        lead=np.median(delay[good]) / 64 if len(good) else np.nan,
                        vs_state=delta.mean(),
                        hit_low=np.quantile(boot, 0.025),
                        hit_high=np.quantile(boot, 0.975),
                    )
                )
        print(split, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{profile}.csv", index=False)
    print(df.query("policy=='fixed' or policy=='0.3'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
