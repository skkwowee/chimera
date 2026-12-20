"""Which CT acts first at a development opening?

Rank first discharge (3 s), first CT taking opposing firearm damage
or killed by T (3/5 s). Different defenders tied at the first tick are
excluded from conditional evaluation and training, but count in total.
Fixed scores use no labels. Fitted rankers train on expanded unique events
only. Pair series bootstrap compares top-one accuracy on the same cases.
No information about true visibility, intent or aim target is assumed.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapcall16 import choose
from gapcross16 import components
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    d, h, _, _ = development()
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    enough = ((h[:, -1, :, 5] > 0).reshape(-1, 2, 5).sum(2) >= 2).all(1)
    quiet = ~np.load(OUT / "fireclock-local.npz")["counts"][:, -1].any(1)
    r = choose(rd, d.seconds.to_numpy(), enough & quiet)
    test = r < len(load_forecasts()[0])
    assert test.sum() == 772
    x = h[r, -1].copy()
    x[:, :, 3:5] = h[r, -2, :, 3:5]
    live = x[:, :, 5] > 0
    ct = live[:, 5:]
    floor = ct / ct.sum(1, keepdims=True)
    dist = np.linalg.norm(x[:, :5, None, :3] - x[:, None, 5:, :3], axis=3)
    near = np.exp(-dist / 800).astype(float) * (live[:, :5, None] & ct[:, None, :])
    aim = np.exp(-degrees(x) / 15).astype(float)
    inc = (near * aim[:, :5, 5:]).sum(1)
    out = (near * aim[:, 5:, :5].transpose(0, 2, 1)).sum(1)
    mass = (inc + out).sum(1, keepdims=True)
    u = (inc - inc.sum(1, keepdims=True) * floor) / mass
    v = (out - out.sum(1, keepdims=True) * floor) / mass
    cross = 2 * u * v
    np.testing.assert_allclose(cross.sum(1), components(h[r])["cross_CT"], atol=1e-12)
    scores = dict(cross=cross, nearest=near.max(1), incoming=inc, outgoing=out, pooled=(inc + out) / mass)
    base = np.stack([near.max(1), inc / mass, out / mass], axis=2)
    models = dict(base=base, plus=np.concatenate([base, cross[:, :, None]], axis=2))
    shot = np.load(OUT / "nextfire-local.npy")[r, 5:]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :5, 5:, 0]
    damage = np.where(gun > 0, gun, 321).min(1)
    deaths = np.load(OUT / "outcomes-local.npz")
    who = deaths["who"][r, 5:]
    killed = np.where((who >= 0) & (who < 5), deaths["when"][r, 5:], 321)
    groups = pd.factorize(d.series.iloc[r])[0]
    g = pd.factorize(d.series.iloc[r[test]])[0]
    n = g.max() + 1
    w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
    rows = []
    for label, times in dict(discharge=shot, damage=damage, killed=killed).items():
        for sec in [3] if label == "discharge" else [3, 5]:
            lag = np.where((times > 0) & (times <= sec * 64), times, 321)
            first = lag.min(1)
            truth = lag == first[:, None]
            any_event = first < 321
            valid = any_event & (truth.sum(1) == 1)
            assert not (truth[valid] & ~ct[valid]).any()
            use = test & valid
            group = g[valid[test]]
            mass_boot = w @ np.bincount(group, minlength=n)
            for split in ("fixed", "teams", "maps"):
                if split == "fixed":
                    pred = scores
                    ctrl = "pooled"
                else:
                    pred = {k: np.full(ct.shape, np.nan) for k in models}
                    ctrl = "base"
                    for _, _, tr, te in folds(d, split == "maps"):
                        a, b = np.isin(r, tr) & valid, np.isin(r, te)
                        if not b.any():
                            continue
                        assert not set(groups[a]) & set(groups[b])
                        train = a[:, None] & ct
                        for name, features in models.items():
                            scale = StandardScaler().fit(features[train])
                            fit = LogisticRegression(C=0.03, max_iter=500).fit(
                                scale.transform(features[train]), truth[train]
                            )
                            assert fit.n_iter_.max() < 500 and np.isnan(pred[name][b]).all()
                            pred[name][b] = fit.predict_proba(
                                scale.transform(features[b].reshape(-1, features.shape[2]))
                            )[:, 1].reshape(-1, 5)
                good = {}
                for name, val in pred.items():
                    assert np.isfinite(val[test]).all()
                    picks = np.where(ct, val, -np.inf).argmax(1)
                    good[name] = picks[use] == lag[use].argmin(1)
                for name, hit in good.items():
                    diff = hit.astype(int) - good[ctrl]
                    boot = w @ np.bincount(group, weights=diff, minlength=n) / mass_boot
                    lo, hi = np.quantile(boot, [0.025, 0.975])
                    rows.append(
                        dict(
                            label=label,
                            seconds=sec,
                            split=split,
                            model=name,
                            control=ctrl,
                            rounds=test.sum(),
                            events=any_event[test].sum(),
                            ties=(any_event & ~valid & test).sum(),
                            unique=use.sum(),
                            hits=hit.sum(),
                            rate=hit.mean(),
                            all_rate=hit.sum() / test.sum(),
                            random=(1 / ct[use].sum(1)).mean(),
                            lead_s=np.median(first[use][hit]) / 64 if hit.any() else np.nan,
                            gain=diff.mean(),
                            low=lo,
                            high=hi,
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gapdefender.csv", index=False)
    print(
        table.query("model!='base'")[
            ["label", "seconds", "split", "model", "unique", "ties", "hits", "rate", "gain", "low", "high"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
