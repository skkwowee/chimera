"""Direct and event-conditioned round models on projected openings.

On the training side of each outer split fit T-win odds given the actual
pair outcome and state. At test time average three hypothetical win
probabilities using the frozen out-of-series pair forecasts. Average over
simultaneous openings within each snapshot. No realized test event enters
a prediction. These Briers concern projected snapshots, not full replays.
"""

import numpy as np
import pandas as pd
from gapconsequence16 import features, labels
from gaplanehold16 import transfer
from gaplanesmoke16 import design
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def state(d, h, r):
    x = h[r, -1]
    live = x[:, :, 5] > 0
    clock = d.seconds.to_numpy()[r]
    phase = x[:, 0, 13]
    count = live.reshape(-1, 2, 5).sum(2)
    gear = [(x[:, :, k] * live).reshape(-1, 2, 5).sum(2) for k in (5, 6, 7)]
    maps = pd.get_dummies(d.iloc[r]["map"]).to_numpy()
    return np.c_[clock, phase, clock * phase, count, phase[:, None] * count, count == 1, *gear, maps]


def fold_predict(train, check, x, y, w, event=None):
    # Equal total training mass per timestamp, even with multiple pairs.
    block = x[train]
    scenarios = [x[check]]
    if event is not None:
        block = np.c_[block, np.eye(3)[event[train], 1:]]
        scenarios = [np.c_[x[check], np.tile(v, (check.sum(), 1))] for v in np.eye(3)[:, 1:]]
    # Remove constant training columns before computing weighted variance.
    varied = np.ptp(block, axis=0) > 0
    block = block[:, varied]
    scenarios = [a[:, varied] for a in scenarios]
    sc = StandardScaler().fit(block, sample_weight=w[train])
    assert np.isfinite(sc.scale_).all()
    fit = LogisticRegression(C=0.03, max_iter=500).fit(sc.transform(block), y[train], sample_weight=w[train])
    assert fit.n_iter_.max() < 500
    return np.stack([fit.predict_proba(sc.transform(q))[:, 1] for q in scenarios], axis=1)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, _, fields, _, masks = design(d, h)
    forms, _ = features(h, r, i, j, fields)
    x = state(d, h, r)
    y = d.win.to_numpy()[r]
    w = 1 / np.bincount(r)[r]
    kill, trade, _ = labels(r, i, j, h[:, -1, :, 5] > 0)
    targets = dict(kill=kill, net=np.where(trade, 0, kill))
    rows = []
    for split in ("teams", "maps", "extra"):
        test = r >= n if split == "extra" else r < n
        cached = np.load(OUT / f"gapconsequence-{split}-local.npz")
        for key, v in dict(r=r, i=i, j=j, quiet=masks["quiet"]).items():
            np.testing.assert_array_equal(cached[key], v[test])
        priors = {
            key: cached[key]
            for key in ("kill_team", "net_geometry", "net_personal", "net_near", "net_angles", "net_team", "net_chain")
        }
        # Keep the total probability that a pair kill goes untraded, but
        # remove or reverse which side benefits.
        both = priors["net_angles"]
        half = (1 - both[:, 0]) / 2
        priors["net_balanced"] = np.c_[both[:, 0], half, half]
        priors["net_reverse_side"] = both[:, [0, 2, 1]]
        direct = dict(state=x, geometry=np.c_[x, forms["geometry"]], angles=np.c_[x, forms["angles"]])
        fitted = {k: np.full(len(r), np.nan) for k in direct}
        paths = {k: np.full((len(r), 3), np.nan) for k in targets}
        partitions = transfer(d, n) if split == "extra" else folds(d, split == "maps")
        for _, name, tr, te in partitions:
            train, check = np.isin(r, tr), np.isin(r, te)
            if not check.any():
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            assert np.isnan(fitted["state"][check]).all()
            for k, z in direct.items():
                fitted[k][check] = fold_predict(train, check, z, y, w)[:, 0]
            for k, v in targets.items():
                paths[k][check] = fold_predict(train, check, x, y, w, v)
        assert all(np.array_equal(np.isfinite(t), test) for t in fitted.values())
        pred = {k: t[test] for k, t in fitted.items()}
        # Keep the held hypothetical paths locally for matched side/rate tests.
        np.savez_compressed(
            OUT / f"gapconscenarios-{split}-local.npz",
            r=r[test],
            i=i[test],
            j=j[test],
            **{k: v[test] for k, v in paths.items()},
        )
        # The direct model can be overconfident after adding many features.
        # A fixed 20% blend checks the impact of smaller changes.
        pred["small_direct"] = 0.8 * pred["state"] + 0.2 * pred["angles"]
        for key, p in priors.items():
            scenarios = paths[key.split("_")[0]][test]
            assert np.isfinite(scenarios).all()
            pred[key] = (p * scenarios).sum(1)
        for scope, mask in {"all": np.ones(test.sum(), bool), "quiet": masks["quiet"][test]}.items():
            idx, rev, count = np.unique(r[test][mask], return_inverse=True, return_counts=True)
            win = d.win.to_numpy()[idx]
            group = pd.factorize(d.series.iloc[idx])[0]
            m = group.max() + 1
            boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
            mass = boot @ np.bincount(group)
            prob = {k: np.bincount(rev, p[mask]) / count for k, p in pred.items()}
            np.savez_compressed(OUT / f"gapconmix-{split}-{scope}-local.npz", r=idx, **prob)
            loss = {k: (win - p) ** 2 for k, p in prob.items()}
            for k, err in loss.items():
                for ref in ["state", "angles", "net_personal", "net_balanced", "small_direct", "net_geometry"]:
                    delta = loss[ref] - err
                    values = np.bincount(group, delta)
                    lo, hi = np.quantile((boot @ values) / mass, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            model=k,
                            ref=ref,
                            windows=len(idx),
                            series=m,
                            brier=err.mean(),
                            gain=delta.mean(),
                            low=lo,
                            high=hi,
                            positive=(values > 0).sum(),
                            shift=np.abs(prob[k] - prob[ref]).mean(),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapconmix.csv", index=False)
    print(
        out.query("ref=='state' and scope=='all' and model in ['angles','net_angles','net_chain','kill_team']")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
