"""Spectator pair forecasts on quiet sides. Require both next shots in ticks 32..192.
A discharge before tick 32 counts as failure, even if there is a later one.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression


def data(h):
    x = h[:, -1]
    live = x[:, :, 5] > 0
    slots = np.arange(10)
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    quiet = ~fire[:, -1].reshape(-1, 2, 5).any(2)
    mask = live & quiet[:, slots // 5] & (live.reshape(-1, 2, 5).sum(2)[:, slots // 5] >= 2)
    u, v = np.where(mask)
    r, i, j = np.where(mask[:, :, None] & mask[:, None, :] & np.triu(slots[:, None] // 5 == slots // 5, 1))
    index = np.zeros_like(live, dtype=int)
    index[u, v] = np.arange(len(u))
    a, b = index[r, i], index[r, j]
    enemy = live[u] & (slots // 5 != v[:, None] // 5)
    delta = x[u, :, :3] - x[u, v, None, :3]
    dist = np.linalg.norm(delta, axis=2)
    yaw = np.rad2deg(np.arctan2(delta[:, :, 1], delta[:, :, 0]))
    aim = np.exp(-abs((yaw - x[u, v, 3, None] + 180) % 360 - 180) / 25) * enemy
    near = np.exp(-dist / 800) * enemy
    sight = np.load(OUT / "pastview-local.npz")["possible"][u, -1, v] & enemy
    ray = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[u, -1, v].any(-1) & enemy
    move = (x[u, v, :2] - h[u, -2, v, :2]) / 125
    pace = np.linalg.norm(move, axis=1)
    close = (move[:, None] * delta[:, :, :2]).sum(2) / dist.clip(min=1)
    pressure = near * aim
    personal = np.c_[
        v >= 5,
        x[u, v, 13],
        x[u, v, 5] / 100,
        x[u, v, 7] / 5000,
        pace,
        enemy.sum(1) / 5,
        near.max(1),
        aim.max(1),
        pressure.max(1),
        sight.any(1),
        ray.any(1),
        (close * near).max(1),
        fire[u, :3, v].any(1),
    ]
    spacing = np.exp(-dist[a, j] / 500)
    pair = np.c_[personal[a] + personal[b], abs(personal[a] - personal[b]), spacing]
    joint = np.c_[
        pair,
        (move[a] * move[b]).sum(1),
        (near[a] * near[b]).max(1),
        (aim[a] * aim[b]).max(1),
        (pressure[a] * pressure[b]).max(1),
        (ray[a] & ray[b]).any(1),
        (sight[a] & sight[b]).any(1),
    ]
    t = np.load(OUT / "nextfire-local.npy")[u, v]
    assert t.max() <= 192
    return u, r, i, j, a, b, personal, pair, joint, t


def fit(x, y, tr, te):
    m = LogisticRegression(C=0.3, max_iter=250, tol=0.00001).fit(x[tr], y[tr])
    assert m.n_iter_.max() < 250
    return m.predict_proba(x[te])[:, 1]


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    u, r, i, j, a, b, personal, pair, joint, t = data(h)
    tick = np.minimum(t[a], t[b])
    y = tick >= 32
    rows = []
    use = np.flatnonzero(r < n)
    group = r * 2 + i // 5
    starts = np.r_[0, np.flatnonzero(np.diff(group[use])) + 1]
    for split in ("teams", "maps"):
        pred = {k: np.full(len(r), np.nan) for k in ("independent", "pair", "joint")}
        for _, _, tr, te in folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            train, test = np.isin(r, tr), np.isin(r, te)
            if not test.any():
                continue
            z = np.full(len(u), np.nan)
            dest = np.isin(u, te)
            z[dest] = fit(personal, t >= 32, np.isin(u, tr), dest)
            pred["independent"][test] = z[a[test]] * z[b[test]]
            pred["pair"][test] = fit(pair, y, train, test)
            pred["joint"][test] = fit(joint, y, train, test)
        for key, p in pred.items():
            assert np.array_equal(np.isfinite(p), r < n)
            high = np.maximum.reduceat(p[use], starts)
            best = use[np.flatnonzero(p[use] == np.repeat(high, np.diff(np.r_[starts, len(use)])))]
            top = best[np.r_[True, np.diff(group[best]) != 0]]
            assert len(top) == len(starts)
            for scope, ix in [("pairs", use), ("top", top), ("p10", top[high >= 0.10]), ("p20", top[high >= 0.20])]:
                if not len(ix):
                    continue
                gain = (pred["pair"][ix] - y[ix]) ** 2 - (p[ix] - y[ix]) ** 2
                by = pd.Series(gain).groupby(d.series.to_numpy()[r[ix]]).agg(["sum", "size"])
                sums = by.to_numpy()[np.random.default_rng(16).integers(len(by), size=(4000, len(by)))].sum(1)
                lo, hi = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
                good = ix[y[ix]]
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        scope=scope,
                        windows=len(top),
                        calls=len(ix),
                        hits=len(good),
                        false_calls=len(ix) - len(good),
                        forecast=p[ix].mean(),
                        rate=y[ix].mean(),
                        lead=np.median(tick[good]) / 64 if len(good) else np.nan,
                        brier=np.mean((p[ix] - y[ix]) ** 2),
                        gain=gain.mean(),
                        lower=lo,
                        upper=hi,
                    )
                )
        np.savez(
            OUT / f"duocall-{split}-local.npz", r=r[use], i=i[use], j=j[use], **{k: v[use] for k, v in pred.items()}
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "duocall.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
