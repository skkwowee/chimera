"""Lagged orientation with current positions on first quiet openings.

Static blockage requires no sampled clear ray in either direction at
either snapshot. Potential sight additionally checks view, smoke and
flash. Missing potential sight alone is not evidence of a wall. Set
concentration to zero if a selected subset has no pairs. Retain all
rounds for each fit. Geometry is spectator knowledge only.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gaprefit16 import design
from history16 import OUT, development, folds
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    d, n, r, _, age, state, bank = design()
    use = age == 0
    r, state = r[use], state[use]
    y = d.win.to_numpy()[r]
    x = development()[1][r, -2:].copy()
    q = x[:, 1].copy()
    q[:, :, 3:5] = x[:, 0, :, 3:5]
    live = q[:, :, 5] > 0
    counts = live.reshape(-1, 2, 5).sum(2)
    valid = live[:, :5, None] & live[:, None, 5:]
    near = np.exp(-np.linalg.norm(q[:, :5, None, :3] - q[:, None, 5:, :3], axis=3) / 800)
    a = np.exp(-degrees(q) / 15)
    weight = near * (a[:, :5, 5:] + a[:, 5:, :5].transpose(0, 2, 1))

    def symmetric(v):
        return (v[:, :, :5, 5:] | v[:, :, 5:, :5].transpose(0, 1, 3, 2)) & valid[:, None]

    seen = symmetric(np.load(OUT / "pastview-local.npz")["possible"][r, -2:])
    rays = symmetric(np.load(OUT / "sightpast-local.npy", mmap_mode="r")[r, -2:].any(-1))
    assert not (seen & ~rays).any()
    masks = dict(
        lag1=valid,
        possible=seen.any(1),
        unseen=valid & ~seen.any(1),
        blocked=valid & ~rays.any(1),
        clear=rays.any(1),
        clear_unseen=rays.any(1) & ~seen.any(1),
        previous=seen[:, 0],
        current=seen[:, 1],
    )
    features = {}
    for key, mask in masks.items():
        mass = (weight * mask).astype(float)
        mass /= mass.sum((1, 2), keepdims=True).clip(min=1e-50)
        signal = (mass.sum(2) ** 2).sum(1) - (mass.sum(1) ** 2).sum(1) - 1 / counts[:, 0] + 1 / counts[:, 1]
        features[key] = np.where(mask.any((1, 2)), signal, 0)
    np.testing.assert_allclose(features["lag1"], bank["lag1"][use])
    test = r < n
    g = pd.factorize(d.series.iloc[r[test]])[0]
    m = g.max() + 1
    w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
    den = w @ np.bincount(g)
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"gaprefit-{split}-first-expanded-local.npz")
        np.testing.assert_array_equal(ref["r"], r[test])
        scores = {k: np.full(len(r), np.nan) for k in features}
        for _, _, tr, te in folds(d, split == "maps"):
            train, check = np.isin(r, tr), np.isin(r, te)
            if not check.any():
                continue
            assert not set(d.series.iloc[r[train]]) & set(d.series.iloc[r[check]])
            for key, value in features.items():
                xx = np.c_[state, value]
                sc = StandardScaler().fit(xx[train], sample_weight=np.ones(train.sum()))
                model = LogisticRegression(C=0.03, max_iter=500).fit(sc.transform(xx[train]), y[train])
                assert model.n_iter_.max() < 500 and np.isnan(scores[key][check]).all()
                scores[key][check] = model.predict_proba(sc.transform(xx[check]))[:, 1]
        np.testing.assert_allclose(scores["lag1"][test], ref["lag1"], atol=1e-6)
        for key, p in scores.items():
            err = (p[test] - y[test]) ** 2
            for ctrl in ["state", "lag1"]:
                diff = (ref[ctrl] - y[test]) ** 2 - err
                draw = w @ np.bincount(g, diff) / den
                low, high = np.quantile(draw, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        ref=ctrl,
                        n=test.sum(),
                        active=masks[key][test].any((1, 2)).sum(),
                        pairs=masks[key][test].sum(),
                        extra_active=masks[key][~test].any((1, 2)).sum(),
                        brier=err.mean(),
                        gain=diff.mean(),
                        low=low,
                        high=high,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapwall.csv", index=False)
    print(out.query("ref=='state'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
