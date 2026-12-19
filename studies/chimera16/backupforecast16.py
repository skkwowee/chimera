"""Forecast two teammates exchanging HP damage with the same opponent within 5s.
Separate player-view proxies and spectator features. Sample the first quiet
nearby window or first injury alert per player-round independently.
"""

import numpy as np
import pandas as pd
from coachbackup16 import signals
from firstrike16 import angles
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression


def features(d, h, r, i, j):
    x = h[:, -1]
    dist, aim = angles(x)
    gap = dist[r, i, j]
    old = np.linalg.norm(h[r, -3, i, :3] - h[r, -3, j, :3], axis=1)
    speed = np.linalg.norm(x[:, :, :2] - h[:, -2, :, :2], axis=2) / 120
    lost = (h[:, -3, :, 5] - x[:, :, 5]) / 100
    gun = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1]
    ready = (gun[:, :, 0] >= 4) & (gun[:, :, 1] > 0) & (gun[:, :, 2] == 0)
    basic = np.c_[i // 5, d.seconds.to_numpy()[r] / 100, x[r, i, 13], x[r, i, 5] / 100, x[r, i, 7] / 5000, gap / 600]
    player = np.c_[basic, ready[r, i], speed[r, i], speed[r, j], (gap - old) / 250, aim[r, i, j], x[r, j, 5] / 100]
    injured = np.c_[player, lost[r, j] > 0, lost[r, j]]
    view = np.load(OUT / "pastview-local.npz")["possible"][:, -1]
    opponent = (np.arange(10) // 5 != i[:, None] // 5) & (x[r, :, 5] > 0)
    obs = []
    for k in [i, j]:
        obs.append(
            np.stack([np.exp(-dist[r, k] / 700), aim[r, k], aim[r, :, k], view[r, k], view[r, :, k]], axis=2)
            * opponent[:, :, None]
        )
    spectator = np.c_[injured, obs[0].max(1), obs[1].max(1), (obs[0] * obs[1]).max(1)]
    return dict(simple=basic, motion=player, health=injured, spectator=spectator)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, rules = signals(h)
    frame = d.iloc[r][["series", "demo", "round", "seconds"]].reset_index(drop=True).assign(slot=i)
    keys = ["series", "demo", "round", "slot"]
    dmg = np.load(OUT / "outcomes-local.npz")["damage"]
    times = np.where(dmg > 0, dmg, 999)
    rows = []
    for cohort in ("near", "injury"):
        ix = np.sort(frame[rules[cohort]].sort_values("seconds").drop_duplicates(keys).index.to_numpy())
        rr, a, b = r[ix], i[ix], j[ix]
        first = np.minimum(times[rr, a], times[rr, :, a])
        other = np.minimum(times[rr, b], times[rr, :, b])
        both = np.maximum(first, other)
        y = both.min(1) <= 320
        lead = np.where(both <= 320, first, 999).min(1)
        use = rr < n
        assert np.array_equal(use, np.arange(len(rr)) < use.sum())
        if cohort == "injury":
            assert use.sum() == 445 and y[use].sum() == 115
        models = features(d, h, rr, a, b)
        for split in ("teams", "maps"):
            pred = {}
            for key, x in models.items():
                p = pred[key] = np.full(use.sum(), np.nan)
                for _, _, tr, te in folds(d, split == "maps"):
                    train = np.isin(rr, tr)
                    test = np.flatnonzero(np.isin(rr, te))
                    if not len(test):
                        continue
                    assert not train[test].any() and np.isnan(p[test]).all()
                    fit = LogisticRegression(C=0.1, max_iter=300).fit(x[train], y[train])
                    assert fit.n_iter_.max() < 300
                    p[test] = fit.predict_proba(x[test])[:, 1]
                assert np.isfinite(p).all()
            np.savez(OUT / f"backupforecast-{cohort}-{split}-local.npz", r=rr[use], i=a[use], j=b[use], **pred)
            for key, p in pred.items():
                for threshold in (0, 0.15, 0.25, 0.4, 0.5):
                    idx = np.flatnonzero(p >= threshold)
                    if not len(idx):
                        continue
                    yes = y[idx]
                    lag = lead[idx][yes]
                    rows.append(
                        dict(
                            cohort=cohort,
                            split=split,
                            model=key,
                            threshold=threshold,
                            calls=len(idx),
                            series=d.iloc[rr[idx]].series.nunique(),
                            hits=yes.sum(),
                            misses=(~yes).sum(),
                            precision=yes.mean(),
                            forecast=p[idx].mean(),
                            recall=yes.sum() / y[use].sum(),
                            lead=np.median(lag) / 64 if len(lag) else np.nan,
                            hits_1s=(lag >= 64).sum(),
                            hits_2s=(lag >= 128).sum(),
                            brier=np.mean((p[idx] - yes) ** 2),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "backupforecast.csv", index=False)
    print(
        out[(out.split == "maps") & ((out.threshold == 0) | ((out.cohort == "injury") & (out.threshold >= 0.4)))]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
