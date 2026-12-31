"""Next distinct attacking teammate after a fresh nonlethal injury. Development only."""

import numpy as np
import pandas as pd
from worldpreaim16 import OUT, degrees, development, rays
from worldteamtrade16 import joint, rotate


def main(*, extension=None, motion=False):
    with np.load(OUT / "refugegrid-local.npz") as f:
        r, t, a, b, start, left, plant = [f[k] for k in ("r", "tick", "i", "j", "start", "remaining", "plant")]
        ix = np.searchsorted(f["off"], [-1, 0])
        np.testing.assert_array_equal(f["off"][ix], [-1, 0])
        data = f["x"]
        x, now = data[:, ix].transpose(1, 0, 2, 3)
        if motion:
            past = data[:, np.flatnonzero(f["off"] == -16).item()].copy()
        del data
    q = np.arange(len(r))
    slot = np.arange(10)
    allowed = (now[:, :, 5] > 0) & (slot // 5 == a[:, None] // 5) & (slot != a[:, None])
    keep = (x[q, a, 5] > 0) & (x[q, b, 5] > 0) & (now[q, b, 5] > 0) & allowed.any(1)
    r, t, a, b, start, left, plant, x, now, allowed = [
        v[keep] for v in (r, t, a, b, start, left, plant, x, now, allowed)
    ]
    assert (a // 5 != b // 5).all()
    d = development()[0].iloc[r].reset_index(drop=True)
    n = len(r)
    row = np.arange(n)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    assert (np.diff(log[:, 0]) >= 0).all()
    y = np.full(n, 10)
    wait = np.full(n, 99)
    discharge = np.full(n, 99)
    fatal = np.zeros(n, bool)
    other_death = np.zeros(n, bool)
    trade_delay = np.full(n, 999)
    ties = 0
    recent = np.zeros((n, 10, 2))
    for h in row:
        lo, hi = np.searchsorted(log[:, 0], [r[h], r[h] + 1])
        _, stamp, s, v, gun, kind, hp = log[lo:hi].T
        dt = stamp - t[h]
        valid = (gun == 1) & (s >= 0) & (s < 10)
        hit = valid & (kind == 0) & (hp > 0) & (v == b[h])
        assert (hit & (dt == 0) & (s == a[h])).any()
        fire = valid & (kind == 2) & (dt <= 0) & (dt > -32)
        np.maximum.at(recent[h, :, 0], s[fire], np.exp(dt[fire] / 8))
        np.add.at(recent[h, :, 1], s[fire], 0.125)
        later = hit & (dt > 0) & (dt <= min(left[h], 64)) & (stamp < plant[h]) & (s // 5 == a[h] // 5) & (s != a[h])
        if later.any():
            first = dt[later].min()
            actors = np.unique(s[later & (dt == first)])
            assert allowed[h, actors].all()
            if len(actors) == 1:
                y[h] = actors[0]
                wait[h] = first
                death = (kind == 1) & (v == b[h]) & (dt == first)
                assert death.sum() <= 1
                fatal[h] = (death & (s == actors[0]) & (gun == 1)).any()
                if fatal[h]:
                    reply = (
                        (kind == 1)
                        & (v == actors[0])
                        & (s >= 0)
                        & (s < 10)
                        & (s // 5 == b[h] // 5)
                        & (s != b[h])
                        & (dt >= first)
                        & (dt <= left[h])
                    )
                    if reply.any():
                        trade_delay[h] = dt[reply].min() - first
                other_death[h] = death.any() and not fatal[h]
                shots = dt[valid & (kind == 2) & (s == actors[0]) & (dt > 0) & (dt <= first)]
                if shots.size:
                    discharge[h] = shots.min()
            else:
                ties += 1
    d = d.assign(trade_delay=trade_delay, helper_fatal=fatal, other_death=other_death)
    print("helper kills, other deaths", fatal.sum(), other_death.sum(), flush=True)
    print("injuries, unique, ties", n, (y < 10).sum(), ties, flush=True)
    u, i = np.where(allowed)
    peer = rotate(allowed)[u, i]
    assert allowed[u, peer].all()
    wall, smoke = rays(d, x, (t - start - 1) / 64)
    clear = wall & ~smoke & (x[:, :, 14, None] < 0.1)
    aim = np.exp(-degrees(x) / 16) * clear

    def near(j):
        return np.exp(-np.linalg.norm(x[u, i, :3] - x[u, j, :3], axis=1) / 600)

    def view(j):
        return np.c_[clear[u, j, b[u]], aim[u, j, b[u]], clear[u, b[u], j], aim[u, b[u], j]]

    base = np.c_[
        np.ones(len(u)),
        near(a[u]),
        near(b[u]),
        now[u, b[u], 5] / 100,
        now[u, i, 5] / 100,
        now[u, a[u], 5] / 100,
        allowed.sum(1)[u],
        recent[u, i],
    ]
    designs = dict(
        distance=base, line=np.c_[base, view(i)[:, 0]], aim=np.c_[base, view(i)], swap=np.c_[base, view(peer)]
    )
    if extension is not None:
        extra = (past[keep], now, b, t - start) if motion else ()
        return extension(d, u, i, allowed, designs, y, wait, recent[:, :, 0] > 0, discharge, *extra)
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    count = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        for name, z in designs.items():
            p = joint(z, u, i, y, series, fold)
            np.testing.assert_allclose(p.sum(1), 1)
            loss = -np.log(p[row, y])
            if name == "distance":
                ref = loss
            sums = np.bincount(ids, weights=loss - ref)
            low, high = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
            pick = p[:, :10].argmax(1)
            assert allowed[row, pick].all()
            prob = p[row, pick]
            for volume in (0.05, 0.1, 0.2):
                calls = []
                for f in np.unique(fold):
                    pool = row[fold == f]
                    calls.extend(pool[np.argsort(-prob[pool], kind="stable")[: round(len(pool) * volume)]])
                c = np.asarray(calls)
                good = pick[c] == y[c]
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        volume=volume,
                        n=n,
                        events=(y < 10).sum(),
                        ties=ties,
                        loss=loss.mean(),
                        delta=(loss - ref).mean(),
                        low=low,
                        high=high,
                        calls=len(c),
                        expected=prob[c].sum(),
                        correct=good.sum(),
                        quarter=(good & (wait[c] >= 16)).sum(),
                        half=(good & (wait[c] >= 32)).sum(),
                        wrong=((~good) & (y[c] < 10)).sum(),
                        residual=(y[c] == 10).sum(),
                    )
                )
    df = pd.DataFrame(rows)
    print(df.query("volume==.1").to_string(index=False))
    df.to_csv(OUT / "worldassistclock16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
