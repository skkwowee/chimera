"""Decompose lag1 first eligible aim geometry using gaprefit16 folds.
Current positions, prior half-second orientation. Each direction normalized
separately except mixed. Higher concentration = fewer effective aim sources
or targets (sum of squared shares less uniform floor). Role contrasts use
T minus CT. Aiming is geometric, including obstructed paths. No actual shot
or victim selection enters. Paired intervals resample 16 scored series.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gaprefit16 import OUT, LogisticRegression, StandardScaler, design, development, folds


def main():
    d, n, r, _, age, state, bank = design()
    ix = age == 0
    r = r[ix]
    base = state[ix]
    h = development()[1]
    x = h[r, -1].copy()
    x[:, :, 3:5] = h[r, -2, :, 3:5]
    live = x[:, :, 5] > 0
    count = live.reshape(-1, 2, 5).sum(2)
    near = np.exp(-np.linalg.norm(x[:, :5, None, :3] - x[:, None, 5:, :3], axis=3) / 800) * (
        live[:, :5, None] & live[:, None, 5:]
    )
    aim = np.exp(-degrees(x) / 15)

    def hhi(s):
        p = s.astype(float)
        p /= p.sum((1, 2), keepdims=True)
        return (p.sum(2) ** 2).sum(1) - 1 / count[:, 0], (p.sum(1) ** 2).sum(1) - 1 / count[:, 1]

    t, c = aim[:, :5, 5:], aim[:, 5:, :5].transpose(0, 2, 1)
    ts, ct = hhi(near * t)
    tt, cs = hhi(near * c)
    u, v = hhi(near * (t + c))
    np.testing.assert_allclose(u - v, bank["lag1"][ix], atol=1e-9)
    signals = dict(
        mixed=u - v,
        T_only=ts - ct,
        CT_only=tt - cs,
        shooters=ts - cs,
        targets=tt - ct,
        T_source=ts,
        CT_source=cs,
        T_target=tt,
        CT_target=ct,
        both_axes=np.c_[ts - cs, tt - ct],
        separate=np.c_[ts, cs, tt, ct],
    )
    out = evaluate(d, n, r, base, signals)
    out.to_csv(OUT / "gapdefend.csv", index=False)
    print(
        out.query(
            "split=='maps' or (archive=='expanded' and model in ['mixed','T_only','CT_only','shooters','targets'])"
        )
        .round(6)
        .to_string(index=False)
    )


def evaluate(d, n, r, base, signals):
    """Paired opening refits. The mixed feature must reproduce the cached lag1 model."""
    y = d.win.to_numpy()[r]
    use = r < n
    group = pd.factorize(d.series.to_numpy()[r[use]])[0]
    boot = np.random.default_rng(16).multinomial(16, np.ones(16) / 16, size=5000)
    mass = boot @ np.bincount(group)
    rows = []
    for split in ["teams", "maps"]:
        partition = []
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(r, tr), np.isin(r, te)
            if b.any():
                assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
                partition.append((a, b))
        for archive in ["expanded", "extra"]:
            cache = np.load(OUT / f"gaprefit-{split}-first-{archive}-local.npz")
            np.testing.assert_array_equal(cache["r"], r[use])
            err = (cache["state"] - y[use]) ** 2
            losses = {}
            beta = {}
            for name, s in signals.items():
                z = np.c_[base, s]
                p = np.full(len(r), np.nan)
                coef = p.copy()
                for train, b in partition:
                    a = train & ~use if archive == "extra" else train
                    sc = StandardScaler().fit(z[a], sample_weight=np.ones(a.sum()))
                    fit = LogisticRegression(C=0.03, max_iter=500).fit(
                        sc.transform(z[a]), y[a], sample_weight=np.ones(a.sum())
                    )
                    assert fit.n_iter_.max() < 500 and np.isnan(p[b]).all()
                    p[b] = fit.predict_proba(sc.transform(z[b]))[:, 1]
                    coef[b] = fit.coef_[0, -1]
                assert np.isfinite(p[use]).all()
                if name == "mixed":
                    np.testing.assert_allclose(p[use], cache["lag1"], atol=1e-7)
                losses[name] = (p[use] - y[use]) ** 2
                beta[name] = coef[use].mean() if s.ndim == 1 else np.nan
            for name, loss in losses.items():
                gain = err - loss
                low, high = np.quantile((boot @ np.bincount(group, gain)) / mass, [0.025, 0.975])
                diff = losses["mixed"] - loss
                lo, hi = np.quantile((boot @ np.bincount(group, diff)) / mass, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        archive=archive,
                        model=name,
                        brier=loss.mean(),
                        beta=beta[name],
                        gain=gain.mean(),
                        low=low,
                        high=high,
                        vs_mixed=diff.mean(),
                        delta_low=lo,
                        delta_high=hi,
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
