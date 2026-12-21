"""Round values of eleven hypothetical first kill and reply paths.

For each outer fold fit the T-win probability given the state and the
training sequence. Evaluate every scenario on every held snapshot. Weight
the resulting values by the held predicted path probabilities. The actual
held path never selects an input. Compare event modeling to a direct
round model with all pooled features, and to the first kill alone.

Two full-replay diagnostics apply fixed log-odds changes to frozen
development forecasts. One resolves the first kill and all replies vs
the state. The other shifts only the predicted value of responses to a
first kill, either over a simpler response model or over the first side.
"""

import numpy as np
import pandas as pd
from gapconmix16 import state
from gapdouble16 import setup
from gaplanehold16 import transfer
from gaplift16 import references
from gapreplychain16 import labels
from gapreplydirect16 import features
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def paths(x, y, event, size, tr, te):
    varied = np.ptp(x[tr], axis=0) > 0
    sc = StandardScaler().fit(x[tr][:, varied])
    train = sc.transform(x[tr][:, varied])
    test = sc.transform(x[te][:, varied])
    if size > 1:
        train = np.c_[train, np.eye(size)[event[tr], 1:]]
    fit = LogisticRegression(C=0.03, max_iter=600).fit(train, y[tr])
    assert fit.n_iter_.max() < 600
    k = test.shape[1]
    effect = np.r_[0, fit.coef_[0, k:]]
    return expit((test @ fit.coef_[0, :k] + fit.intercept_[0])[:, None] + effect)


def main():
    d, h, _, _ = development()
    core = load_forecasts()[0]
    n = len(core)
    x = state(d, h, np.arange(len(d)))
    direct = features(d, h)[0]["direct"]
    y = d.win.to_numpy()
    killer, _, reply = labels(h)
    side = np.where(killer < 0, 0, 1 + killer // 5)
    sequence = np.where(killer < 0, 0, 1 + reply + 5 * (killer // 5))
    grid = {"simple": (x, None, 1), "pooled": (direct, None, 1), "opener": (x, side, 3), "sequence": (x, sequence, 11)}
    stats = []
    for split in ("teams", "maps", "extra"):
        idx = np.flatnonzero((np.arange(len(d)) >= n) == (split == "extra"))
        estimates = {k: np.full((len(d), q), np.nan) for k, (_, _, q) in grid.items()}
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            assert np.isnan(estimates["simple"][te]).all()
            for k, (featureset, event, size) in grid.items():
                estimates[k][te] = paths(featureset, y, event, size, tr, te)
        assert all(np.array_equal(np.flatnonzero(np.isfinite(p).all(1)), idx) for p in estimates.values())
        with np.load(OUT / f"gapreplymix-{split}-local.npz") as z:
            np.testing.assert_array_equal(idx, z["r"])
            path = z["full"]
            first = np.c_[path[:, 0], path[:, 1:6].sum(1), path[:, 6:].sum(1)]
            conditional = estimates["sequence"][idx]
            p = {k: (z[k] * conditional).sum(1) for k in z.files if k != "r"}
        p.update(
            simple=estimates["simple"][idx, 0],
            pooled=estimates["pooled"][idx, 0],
            opener=(estimates["opener"][idx] * first).sum(1),
        )
        assert all(((v > 0) & (v < 1)).all() for v in p.values())
        np.savez_compressed(OUT / f"gapreplyvalue-{split}-local.npz", r=idx, conditional=conditional, **p)
        diff = setup(d, idx)
        err = {k: (v - y[idx]) ** 2 for k, v in p.items()}
        for k, loss in err.items():
            for ctrl in ("simple", "pooled", "opener", "base", "wrong", "masked"):
                stats.append(
                    dict(
                        split=split,
                        reference="standalone",
                        model=k,
                        control=ctrl,
                        n=len(idx),
                        brier=loss.mean(),
                        **diff(err[ctrl] - loss),
                    )
                )
        if split == "extra":
            continue
        w = weights(core)
        refs = references(split, y[idx], w)
        with np.load(OUT / f"gapconmix-{split}-all-local.npz") as z:
            shift = np.zeros(n)
            shift[z["r"]] = logit(z["net_angles"]) - logit(z["net_balanced"])
        with np.load(OUT / f"gapallocparts-{split}-uniform-local.npz") as z:
            shift += 0.08 * (z["position"] + z["cues"])
        refs["involvement"] = expit(logit(refs["candidate"]) + shift)
        for key, reference in refs.items():
            baseline = (reference - y[idx]) ** 2
            for k, ctrl in [
                ("opener", "simple"),
                ("full", "simple"),
                ("full", "opener"),
                ("base", "opener"),
                ("full", "base"),
                ("full", "wrong"),
                ("full", "independent"),
                ("normalized", "base"),
                ("full", "masked"),
            ]:
                v = expit(logit(reference) + logit(p[k]) - logit(p[ctrl]))
                loss = (v - y[idx]) ** 2
                a = interval(core, w, baseline - loss)
                stats.append(
                    dict(
                        split=split,
                        reference=key,
                        model=k,
                        control=ctrl,
                        n=n,
                        brier=w @ loss,
                        gain=a["gain"],
                        low=a["lower"],
                        high=a["upper"],
                        improved=a["improved"],
                    )
                )
    table = pd.DataFrame(stats)
    table.to_csv(OUT / "gapreplyvalue.csv", index=False)
    print(table.query("model=='full' and reference in ['standalone','involvement']").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
