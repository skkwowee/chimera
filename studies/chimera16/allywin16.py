"""Can predicted two-way helper exchanges improve injury-time round forecasts?
Nested series folds inside each team/map split. Compare observed injury state,
raw helper geometry and probability summaries, never using actual subsequent hits
as winner predictors. The earliest subset retains one sampled injury per round.
"""

import numpy as np
import pandas as pd
from allyduel16 import design
from history16 import OUT, development, folds, load_forecasts
from impactgroup16 import features
from impacthelper16 import candidates
from impactoccur16 import fit
from impactvalue16 import state
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, idx, k, *_ = candidates(d, h)
    e, ii, kk, blocks, target, _ = design(d, h)
    np.testing.assert_array_equal([e, ii, kk], [r[idx], idx, k])
    base = state(d, h, r, j)
    direct = np.c_[base, features(d, h, r, j, idx, k)["team"]]
    truth = d.win.to_numpy()[r] == (j < 5)
    age = np.load(OUT / "retaliate-local.npz")["event"][r, j, 0]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    time = d.seconds.to_numpy()[r] * 64 - age
    order = np.lexsort((j, time, rd))
    first = np.zeros(len(r), bool)
    first[order[np.r_[True, np.diff(rd[order]) != 0]]] = True

    def pool(v):
        out = np.full((len(r), v.shape[1]), -np.inf)
        np.maximum.at(out, idx, v)
        return np.where(np.isfinite(out), out, 0)

    raw = np.c_[direct, pool(blocks["line"][:, blocks["base"].shape[1] :])]
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"allyduel-{split}-local.npz")
        use = r < n
        pred = {
            key: np.full(len(r), np.nan)
            for key in ["state", "direct", "raw", "base", "line", "compact", "ally", "shooter", "net", "joint", "total"]
        }
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.flatnonzero(np.isin(r, tr)), np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            group = pd.factorize(d.series.iloc[r[a]], sort=True)[0] % 3
            probs = {key: np.full((len(e), 2), np.nan) for key in ("line", "base")}
            for train, test in [(a[group != i], a[group == i]) for i in range(3)] + [(a, b)]:
                assert not set(d.series.iloc[r[train]]) & set(d.series.iloc[r[test]])
                u, v = np.isin(idx, train), np.isin(idx, test)
                if not v.any():
                    continue
                for key, p in probs.items():
                    sc = StandardScaler()
                    x = blocks[key]
                    m = LogisticRegression(C=0.01, max_iter=400).fit(sc.fit_transform(x[u]), target[u])
                    assert np.isnan(p[v]).all() and m.n_iter_.max() < 400
                    p[v] = m.predict_proba(sc.transform(x[v]))[:, 1:]
                    if test is b:
                        np.testing.assert_allclose(p[v], cache[key][v[e < n], 1:], atol=1e-7)
            assert all(np.isfinite(p[np.isin(idx, np.r_[a, b])]).all() for p in probs.values())
            peak = pool(probs["line"])
            total = np.zeros_like(peak)
            np.add.at(total, idx, probs["line"])
            models = dict(
                state=base,
                direct=direct,
                raw=raw,
                base=np.c_[direct, pool(probs["base"])],
                line=np.c_[direct, peak],
                total=np.c_[direct, total.clip(0, 1)],
                compact=np.c_[base, peak],
                ally=np.c_[direct, peak[:, 0]],
                shooter=np.c_[direct, peak[:, 1]],
                net=np.c_[direct, peak[:, 0] - peak[:, 1]],
                joint=np.c_[raw, peak],
            )
            for key, x in models.items():
                assert np.isnan(pred[key][b]).all()
                pred[key][b] = fit(x, truth, a, b)
        assert all(np.array_equal(np.isfinite(p), use) for p in pred.values())
        np.savez(OUT / f"allywin-{split}-local.npz", r=r[use], j=j[use], **{key: p[use] for key, p in pred.items()})
        for scope, mask in [("all", use), ("first", use & first)]:
            f = d.iloc[r[mask]].reset_index(drop=True)
            w = weights(f)
            for key, ctrl in [
                ("direct", "state"),
                ("raw", "direct"),
                ("compact", "state"),
                ("line", "direct"),
                ("total", "direct"),
                ("total", "line"),
                ("line", "base"),
                ("line", "ally"),
                ("line", "shooter"),
                ("net", "direct"),
                ("joint", "raw"),
            ]:
                loss = (truth[mask] - pred[key][mask]) ** 2
                gain = (truth[mask] - pred[ctrl][mask]) ** 2 - loss
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        n=len(f),
                        model=key,
                        control=ctrl,
                        brier=w @ loss,
                        **interval(f, w, gain),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "allywin.csv", index=False)
    print(out.query("scope=='all' or model=='line' and control=='direct'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
