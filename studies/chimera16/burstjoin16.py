"""Spectator call at first firearm shot after 32 quiet ticks for the side.
Predict which other pre-shot live teammate fires within one second, any target.
Sampled rounds extend through the window. No claim of communication or intent.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression


def dataset():
    g = np.load(OUT / "burstpose-local.npy")
    reply = np.load(OUT / "burstreply-local.npy")
    z = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    view = np.load(OUT / "pastview-local.npz")["possible"]
    r, i = np.where(g[..., 0] > 0)
    age = g[r, i, 0].astype(int) - 1
    t = 15 - age // 8
    assert ((age >= 64) & (age <= 95)).all()
    ally = np.arange(10) // 5 == i[:, None] // 5
    quiet = ~(reply[r, i, :, 1:3].any(2) & ally).any(1)
    u, j = np.where(
        quiet[:, None] & ally & (np.arange(10) != i[:, None]) & (z[r, t, :, 5] > 0) & (z[r, t - 1, :, 5] > 0)
    )
    r, i, t = r[u], i[u], t[u]
    src = g[r, i]
    dst = z[r, t, j]
    xyz = z[r, t, :, :3].copy()
    xyz[:, :, 2] += 45
    opp = (np.arange(10) // 5 != i[:, None] // 5) & (z[r, t, :, 5] > 0)
    assert opp.any(1).all()
    delta = xyz - src[:, None, 1:4]

    def unit(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1)

    def dot(yaw, pitch, vec):
        y, p = np.deg2rad(yaw), np.deg2rad(pitch)
        f = np.c_[np.cos(y) * np.cos(p), np.sin(y) * np.cos(p), -np.sin(p)]
        return np.degrees(np.arccos((unit(vec) * f[:, None]).sum(-1).clip(-1, 1)))

    eye = dst[:, :3] + [0, 0, 64]
    dist = np.linalg.norm(xyz - eye[:, None], axis=2)
    aim = dot(dst[:, 3], dst[:, 4], xyz - eye[:, None])
    sight = view[r, 4 + t // 4, j] & opp
    near = np.exp(-dist / 750) * opp
    ready = np.exp(-aim / 15) * opp
    sep = np.linalg.norm(eye - src[:, 1:4], axis=1)
    speed = np.linalg.norm(dst[:, :2] - z[r, t - 1, j, :2], axis=1) * 8
    simple = np.c_[np.exp(-sep / 500), i >= 5]
    base = np.c_[
        simple,
        speed / 250,
        dst[:, 5] / 100,
        near.max(1),
        ready.max(1),
        (near * ready).max(1),
        sight.any(1),
        opp.sum(1) / 5,
    ]

    def joint(yaw, pitch):
        err = dot(yaw, pitch, delta)
        match = np.exp(-err / 8) * opp
        return np.c_[base, match.max(1), (match * ready).max(1), (match * near).max(1), (match * sight).max(1)]

    blocks = dict(
        distance=simple, context=base, shot=joint(src[:, 5], src[:, 4]), prior=joint(z[r, t, i, 3], z[r, t, i, 4])
    )
    return r, r * 10 + i, reply[r, i, j, 0], blocks


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, event, ticks, blocks = dataset()
    y = ticks > 0
    rows = []
    for split in ["teams", "maps"]:
        pred = {k: np.full(len(r), np.nan) for k in blocks}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
            for key, x in blocks.items():
                model = LogisticRegression(C=1, max_iter=500).fit(x[a], y[a])
                assert np.isnan(pred[key][b]).all() and model.n_iter_.max() < 500
                pred[key][b] = model.predict_proba(x[b])[:, 1]
        idx = np.flatnonzero(r < n)
        for key, p in pred.items():
            assert np.array_equal(np.isfinite(p), r < n)
            top = pd.Series(p[idx], index=idx).groupby(event[idx]).idxmax().to_numpy()
            for scope, ix in [("candidate", idx), ("top", top), ("above_half", top[p[top] >= 0.5])]:
                if not len(ix):
                    continue
                win = ticks[ix][y[ix]]
                delta = (pred["context"][ix] - y[ix]) ** 2 - (p[ix] - y[ix]) ** 2
                by = pd.Series(delta).groupby(d.series.to_numpy()[r[ix]]).agg(["sum", "size"])
                draws = np.random.default_rng(16).integers(len(by), size=(4000, len(by)))
                sums = by.to_numpy()[draws].sum(1)
                lo, hi = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        scope=scope,
                        events=len(top),
                        calls=len(ix),
                        coverage=len(ix) / len(top) if scope != "candidate" else np.nan,
                        alarms=(~y[ix]).sum(),
                        rate=y[ix].mean(),
                        forecast=p[ix].mean(),
                        timely_half_second=int((win >= 32).sum()),
                        lead_ms=np.median(win) * 1000 / 64,
                        brier=np.mean((p[ix] - y[ix]) ** 2),
                        gain=delta.mean(),
                        lower=lo,
                        upper=hi,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "burstjoin.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
