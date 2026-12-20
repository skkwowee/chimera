"""Predict victim-side wins at surviving impacts. Intermediate forecasts
use series cross-fitting within each team/map outer training set.
"""

import numpy as np
import pandas as pd
from allcompete16 import dataset
from history16 import OUT, folds, load_forecasts
from impactoccur16 import fit
from sklearn.model_selection import GroupKFold


def main():
    d, r, ev, keep, labels, xs, alive, _ = dataset()
    z = dict(np.load(OUT / "alltrain-local.npz"))
    j = z["j"][ev]
    same = np.arange(10) // 5 == j[:, None] // 5
    hp = z["pose"][ev, 0, :, 5].copy()
    hp[np.arange(len(j)), j] = np.load(OUT / "allseverity-local.npy")[ev, 0]
    sides = [np.where(m, hp, 0) for m in [same, ~same]]
    state = np.column_stack([j >= 5, z["tick"][ev], *[v for h in sides for v in ((h > 0).sum(1), h.sum(1))]])
    y = d.win.to_numpy()[r] == (j < 5)
    series = d.series.to_numpy()[r]
    scored = r < len(load_forecasts()[0])
    use = scored & keep & alive
    assert use.sum() == 3211
    first = np.zeros_like(use)
    for ix in pd.Series(r).groupby(r).indices.values():
        candidates = ix[keep[ix]]
        if len(candidates):
            first[candidates[np.argmin(z["tick"][ev[candidates]])]] = True
    rows = []
    for split in ("teams", "maps"):
        pred = {}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(r, tr) & alive, np.isin(r, te) & alive & keep
            if not b.any():
                continue
            assert not set(series[a]) & set(series[b])
            idx = np.flatnonzero(a)
            pairs = [(a, b)]
            for u, v in GroupKFold(4).split(idx, groups=series[idx]):
                pairs.append((np.isin(np.arange(len(r)), idx[u]), np.isin(np.arange(len(r)), idx[v])))
            q = np.full((len(r), 3), np.nan)
            for train, test in pairs:
                assert not set(series[train]) & set(series[test])
                for c, key in enumerate(["return_first", "ally", "continuation"]):
                    q[test, c] = fit(xs["aim"], labels[key], train, test)
            assert np.isfinite(q[a | b]).all()
            base = np.c_[state, xs["impact"]]
            direct = np.c_[state, xs["aim"]]
            for name, x in dict(
                state=state,
                impact=base,
                aim=direct,
                reply=np.c_[base, q[:, 0]],
                three=np.c_[base, q],
                combined=np.c_[direct, q],
            ).items():
                p = pred.setdefault(name, np.full(len(r), np.nan))
                assert np.isnan(p[b]).all()
                p[b] = fit(x, y, a & keep, b)
        for scope, m in dict(spaced=use, first=use & first).items():
            group = pd.factorize(series[m])[0]
            n = group.max() + 1
            w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
            for name, p in pred.items():
                err = (p[m] - y[m]) ** 2
                assert np.isfinite(err).all()
                for ref in ["impact", "aim"]:
                    gain = (pred[ref][m] - y[m]) ** 2 - err
                    sample = w @ np.bincount(group, gain) / (w @ np.bincount(group))
                    low, high = np.quantile(sample, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            n=m.sum(),
                            rounds=len(np.unique(r[m])),
                            model=name,
                            brier=err.mean(),
                            mean=p[m].mean(),
                            rate=y[m].mean(),
                            ref=ref,
                            gain=gain.mean(),
                            low=low,
                            high=high,
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "allvalue.csv", index=False)
    print(df.query("ref=='impact'").to_string(index=False))


if __name__ == "__main__":
    main()
