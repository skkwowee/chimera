"""Predict occurrence separately from ranking in the non-overlap injury test.
Calibrate on other series inside each outer training fold where possible.
Use grouped rounds for inner folds when only one training series remains. Scores are for any
helper-first response. Named calls must also select the correct candidate.
"""

import sys

import numpy as np
import pandas as pd
from allspace16 import extract
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit
from scipy.special import logit
from sklearn.model_selection import GroupKFold


def context(ev, k, rev, archive):
    z = dict(np.load(OUT / f"{archive}-local.npz"))
    pose = z["pose"][ev]
    victim = z["j"][ev]
    shooter = z["i"][ev]
    row = np.arange(len(ev))
    prior = np.zeros((len(z["r"]), 4))
    for ix in pd.Series(z["r"]).groupby(z["r"]).indices.values():
        t = z["tick"][ix]
        age = t[:, None] - t
        before = (age > 0) & (age <= 32)
        same = z["i"][ix, None] == z["i"][ix]
        received = z["j"][ix, None] == z["j"][ix]
        prior[ix] = np.c_[before.sum(1), (same & before).sum(1), (received & before).sum(1), (age == 0).sum(1) - 1]
    speed = np.linalg.norm(pose[:, 0, :, :2] - pose[:, 1, :, :2], axis=2) / 62.5
    gap = np.linalg.norm(pose[row, 0, victim, :3] - pose[row, 0, shooter, :3], axis=1)
    x = np.c_[
        prior[ev],
        victim >= 5,
        np.bincount(rev),
        pose[row, 0, victim, 5],
        pose[row, 0, shooter, 5],
        speed[row, victim],
        speed[row, shooter],
        np.exp(-gap / 800),
    ]
    return x, speed[rev, k]


def main():
    extra = "--extra" in sys.argv
    archive = "alltrain" if extra else "allhit"
    profile = "allgateextra" if extra else "allgate"
    d = development()[0]
    r, ev, k, start, rev, lag, keep, y, models = extract(d, archive)
    x = models["sequence"]
    state, speed = context(ev, k, rev, archive)
    truth = np.maximum.reduceat(y, start)
    series = d.series.to_numpy()[r]
    scored = r < len(load_forecasts()[0])
    assert np.array_equal(scored, np.arange(len(ev)) < 9391)
    rows = []
    for split in ("teams", "maps"):
        pred = {key: np.full(len(ev), np.nan) for key in ("peak", "sum", "cal", "event", "direct", "history")}
        cache = np.load(OUT / f"allspace-{split}-local.npz")
        np.testing.assert_array_equal(cache["ev"], ev[scored])
        best = np.full(len(ev), -1)
        minimum = 999
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.flatnonzero(np.isin(r, tr)), np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            p = np.zeros(len(k))
            minimum = min(minimum, np.unique(series[a]).size)
            groups = series if np.unique(series[a]).size >= 3 else r
            for u, v in [*((a[i], a[j]) for i, j in GroupKFold(3).split(a, groups=groups[a])), (a, b)]:
                assert not set(groups[u]) & set(groups[v])
                assert not set(series[u]) & set(series[b])
                src, dest = np.isin(rev, u), np.isin(rev, v)
                assert not p[dest].any()
                p[dest] = fit(x, y, src, dest)
            if not extra:
                np.testing.assert_allclose(p[np.isin(rev, b)], cache["sequence"][np.isin(rev, b)])
            top = np.lexsort((k, -p, rev))[start]
            best[b] = top[b]
            maximum = p[top]
            total = np.add.reduceat(p, start)
            pred["peak"][b] = maximum[b]
            pred["sum"][b] = total[b].clip(0, 1)
            calib = np.c_[logit(maximum.clip(0.00001, 0.99999)), maximum]
            event = np.c_[calib, total, maximum / total.clip(min=1e-8)]
            direct = np.c_[np.maximum.reduceat(x, start, axis=0), state]
            history = np.c_[event, state, speed[top], x[top, 2] - x[top, 8]]
            train = a[keep[a]]
            for key, f in dict(cal=calib, event=event, direct=direct, history=history).items():
                pred[key][b] = fit(f, truth, train, b, c=0.1)
        assert all(np.array_equal(np.isfinite(p), scored) for p in pred.values())
        assert (best[scored] >= 0).all()
        if extra:
            assert minimum >= 3
            pred["old_peak"] = np.full(len(ev), np.nan)
            pred["old_peak"][scored] = np.load(OUT / f"allgate-{split}-local.npz")["peak"]
        test = keep & scored
        np.savez(
            OUT / f"{profile}-{split}-local.npz",
            ev=ev[scored],
            keep=test[scored],
            best=best[scored],
            **{k: p[scored] for k, p in pred.items()},
        )
        for key, p in pred.items():
            gain = ((truth - pred["peak"]) ** 2 - (truth - p) ** 2)[test]
            by = pd.Series(gain).groupby(series[test]).agg(["sum", "size"])
            draw = by.to_numpy()[np.random.default_rng(16).integers(len(by), size=(5000, len(by)))].sum(1)
            low, high = np.quantile(draw[:, 0] / draw[:, 1], [0.025, 0.975])
            for level in (0, 0.2, 0.4):
                ix = np.flatnonzero(test & (p >= level))
                if not len(ix):
                    continue
                pick = best if key != "old_peak" else np.load(OUT / f"allgate-{split}-local.npz")["best"]
                good = ix[y[pick[ix]]]
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        min_series=minimum,
                        level=level,
                        brier=np.mean((p[test] - truth[test]) ** 2),
                        gain=gain.mean(),
                        lower=low,
                        upper=high,
                        calls=len(ix),
                        coverage=len(ix) / test.sum(),
                        events=truth[ix].sum(),
                        forecast=p[ix].mean(),
                        rate=truth[ix].mean(),
                        named=len(good),
                        misses=len(ix) - len(good),
                        lead=np.median(lag[good]) / 64 if len(good) else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{profile}.csv", index=False)
    print(out.query("level==.2 or (level==.4 and split=='maps')").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
