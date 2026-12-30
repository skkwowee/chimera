"""First death clock, next-death trades and first damage. Development spectator only."""

import numpy as np
import pandas as pd
from worldopenrisk16 import OUT, degrees, load, rays
from worldteamtrade16 import joint


def main(*, extension=None):
    d, x, k, age, stop = load()
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    dead = log[log[:, 5] == 1]
    first = dead[np.searchsorted(dead[:, 0], d.trigger_row), 1]
    assert np.all(np.diff(dead[:, 1])[np.diff(dead[:, 0]) == 0] >= 0)
    take = (first == d.trigger_tick.to_numpy()) & ((x[:, 1, :, 5] > 0).sum(1) == 9)
    d = d.loc[take].reset_index(drop=True)
    past, now = x[take, 0], x[take, 1]
    k, age, stop = k[take], age[take], stop[take]
    assert d.trigger_row.is_unique
    n = len(d)
    trade = np.full(n, 10)
    lead = np.full(n, -1)
    for h, (r, t, plant) in enumerate(zip(d.trigger_row, d.trigger_tick, d.trigger_plant, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, tick, a, b, gun, kind, hp = log[lo:hi].T
        end = t + stop[h]
        event = np.flatnonzero((tick == end) & (kind == 1))
        if end >= plant or stop[h] > 320 or len(event) != 1:
            continue
        e = event[0]
        s = a[e]
        if b[e] != k[h] or not gun[e] or not 0 <= s < 10 or s // 5 == k[h] // 5 or now[h, s, 5] <= 0:
            continue
        trade[h] = s
        pair = ((a == s) & (b == k[h])) | ((a == k[h]) & (b == s))
        hits = tick[pair & (kind == 0) & (hp > 0) & (tick <= end)]
        if len(hits):
            lead[h] = hits.min() - t
    print(n, (trade < 10).sum(), (lead >= 16).sum())
    u, i = np.where((now[:, :, 5] > 0) & (np.arange(10) // 5 != k[:, None] // 5))
    assert len(i) == 4 * n
    j = k[u]
    vis, fog = rays(d, now, age / 64)
    aim = np.exp(-degrees(now) / 16)
    dist = np.linalg.norm(now[u, i, :3] - now[u, j, :3], axis=1)
    speed = np.linalg.norm(now[:, :, :2] - past[:, :, :2], axis=2).clip(0, 70) / 70
    base = np.c_[np.ones(len(u)), np.exp(-dist / 600), now[u, i, 5] / 100, now[u, j, 5] / 100, i < 5, age[u] / 6400]
    cues = np.c_[
        aim[u, i, j],
        aim[u, j, i],
        vis[u, i, j],
        fog[u, i, j],
        now[u, i, 14].clip(0, 2),
        now[u, j, 14].clip(0, 2),
        speed[u, i],
        speed[u, j],
    ]
    swap = np.arange(len(u)).reshape(n, 4)[:, [1, 2, 3, 0]].ravel()
    assert (u[swap] == u).all() and (i[swap] != i).all()
    if extension is not None:
        return extension(d, past, now, k, age, stop, trade, lead, u, i, base, cues, swap)
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    count = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
    rows = []
    for limit in (64, 320):
        y = np.where(stop <= limit, trade, 10)
        early = np.where(lead >= 16, y, 10)
        for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
            losses = {}
            for name, features in dict(
                base=base,
                aim=np.c_[base, cues[:, :2]],
                sight=np.c_[base, cues[:, 2:6]],
                motion=np.c_[base, cues[:, 6:]],
                swap=np.c_[base, cues[swap]],
                own=np.c_[base, cues],
            ).items():
                p = joint(features, u, i, early, series, fold)
                loss = -np.log(p[np.arange(n), early])
                losses[name] = loss
                sums = np.bincount(ids, weights=loss - losses["base"])
                lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                q = p[:, :10].max(1)
                who = p[:, :10].argmax(1)
                call = q >= 0.1
                good = call & (who == early)
                rows.append(
                    dict(
                        seconds=limit // 64,
                        split=split,
                        model=name,
                        rounds=n,
                        trades=(y < 10).sum(),
                        before=((y < 10) & (lead > 0)).sum(),
                        quarter=(early < 10).sum(),
                        half=((y < 10) & (lead >= 32)).sum(),
                        nll=loss.mean(),
                        delta=sums.sum() / n,
                        low=lo,
                        high=hi,
                        calls=call.sum(),
                        expected=q[call].sum(),
                        correct=good.sum(),
                        false=(call & ~good).sum(),
                        half_hits=(good & (lead >= 32)).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "worldopentradeonset16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
