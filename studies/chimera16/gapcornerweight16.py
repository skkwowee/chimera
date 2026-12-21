"""Test whether gains at later sampled deaths reflect weighting by fight count.

Refit the compact round models with equal training round weights or just
the earliest sampled kill per round. The tactical model is frozen. No
round length or future fight count enters forecasting. Development only.
"""

import numpy as np
import pandas as pd
from gapcornerfit16 import aggregate
from gapcornerval16 import scenarios
from gaplanehold16 import transfer
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r = np.flatnonzero(t["first_tick"] > 0)
    y = d.win.to_numpy()[r]
    feature, _ = scenarios(r)
    q = t["second_victim"][r] + 1
    with np.load(OUT / "gaplivecache-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        phase = z["x"][:, -1, :, 13].max(1)
    clock = d.seconds.to_numpy()[r] + t["first_tick"][r] / 64
    context = np.c_[clock, phase, clock * phase, t["killer"][r] // 5]
    x = np.concatenate([np.broadcast_to(context[:, None], (len(q), 11, 4)), feature], axis=2)
    rd = d.iloc[r].groupby(["series", "demo", "round"]).ngroup().to_numpy()
    first = np.full(rd.max() + 1, np.inf)
    np.minimum.at(first, rd, clock)
    weight = dict(all=np.ones(len(y)), rounds=1 / np.bincount(rd)[rd], first=(clock == first[rd]).astype(float))
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        with np.load(OUT / f"gapcornerfit-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            p = aggregate(idx, z["e"], z["b"], z["cues"], 10)
        with np.load(OUT / f"gapcornercheck-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            base = z["simple"]
            earlier = z["compact_actual"]
        g = pd.factorize(d.series.iloc[idx])[0]
        m = g.max() + 1
        boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=10000)
        for mode, w in weight.items():
            v = np.full((len(r), 11), np.nan)
            direct = np.full(len(r), np.nan)
            for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
                a = np.flatnonzero(np.isin(r, tr) & (w > 0))
                b = np.isin(r, te)
                if not b.any():
                    continue
                assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
                assert not name or name not in set(d["map"].iloc[tr])
                assert np.isnan(direct[b]).all()
                for scenarios_on in (True, False):
                    xx = x[a, q[a] if scenarios_on else 0]
                    mass = w[a] / w[a].mean()
                    sc = StandardScaler().fit(xx, sample_weight=mass)
                    model = LogisticRegression(C=0.03, max_iter=500).fit(sc.transform(xx), y[a], sample_weight=mass)
                    assert model.n_iter_.max() < 500
                    if scenarios_on:
                        v[b] = model.predict_proba(sc.transform(x[b].reshape(-1, x.shape[2])))[:, 1].reshape(-1, 11)
                    else:
                        direct[b] = model.predict_proba(sc.transform(x[b, 0]))[:, 1]
            assert np.array_equal(np.isfinite(direct), use)
            pred = (v[use] * p).sum(1)
            if mode == "all":
                np.testing.assert_allclose(pred, earlier, atol=1e-6)
                np.testing.assert_allclose(direct[use], base, atol=1e-6)
            for key, wt in weight.items():
                s = wt[use]
                loss = (pred - y[use]) ** 2
                for ref, u in dict(direct=direct[use], prior=earlier).items():
                    total = np.bincount(g, s * ((u - y[use]) ** 2 - loss))
                    lo, hi = np.quantile((boot @ total) / (boot @ np.bincount(g, s)), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            train=mode,
                            scope=key,
                            ref=ref,
                            n=(s > 0).sum(),
                            brier=np.average(loss, weights=s),
                            gain=total.sum() / s.sum(),
                            low=lo,
                            high=hi,
                            improved=(total > 0).sum(),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapcornerweight.csv", index=False)
    print(out.query("train==scope and ref=='direct'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
