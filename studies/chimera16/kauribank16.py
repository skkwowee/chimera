"""Kauri · who begins an exchange and who converts it?

Use Iroko's ordered development preplant clocks, first death, trade,
survival and audio estimates. Each candidate edge has victim V, source
K. The first exchange is the earliest opposing firearm HP through the
first death or tick 192, including ties at the death tick. If no such
HP and a known opposing casualty, that kill itself opens the exchange
(including utility). Tape order breaks HP ties. A first death lacking
a known live opponent is outside the 50 links. It gets a separate
scoring class and trains as no attributed kill. Never select pauses by
future activity. Labeling and feature creation are disjoint.

Most recent reticle poses are from or before the pause, in ticks.
Aiming is a proxy head or torso ray. Reusing the current body position
with an earlier aim separates angular correction from translation.
Extrapolation is unconstrained and short. Timers, recoil, flash,
visibility and hearing are estimates from spectator demos. Neither
destination of a bullet nor player attention is observed here.
"""

import numpy as np
from history16 import OUT
from irokobank16 import BANK, K, V
from reticleboard16 import clocks

FILE = OUT / "kauribank-local.npz"
REV = 5 * K + V % 5


def targets(t):
    log = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(log[:, 0], [t["g"], t["g"] + 1])
    n = len(lo)
    first = np.full(n, 50)
    lag = np.full(n, 999)
    hp = np.zeros(n, int)
    kill = np.where(t["author"] >= 0, 5 * (t["start"] // 2) + t["author"], 50)
    for b, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, gun, kind, dmg = log[l:h].T
        dt = tick - t["clock"][b]
        good = (
            (i >= 0)
            & (j >= 0)
            & (i // 5 != j // 5)
            & (gun == 1)
            & (kind == 0)
            & (dmg > 0)
            & (dt > 0)
            & (dt <= min(192, t["delay"][b]))
        )
        idx = np.flatnonzero(good)
        if len(idx):
            a = idx[0]
            first[b] = 5 * j[a] + i[a] % 5
            lag[b] = dt[a]
            hp[b] = dmg[a]
        elif kill[b] < 50:
            first[b] = kill[b]
            lag[b] = t["delay"][b]
    valid = t["live"][:, K] & t["live"][:, V]
    ix = np.flatnonzero(first < 50)
    assert valid[ix, first[ix]].all()
    assert (lag[ix] <= t["delay"][ix]).all()
    assert (t["first_hit"][hp > 0] == lag[hp > 0]).all()
    assert not ((t["first_hit"] < lag) & (t["first_hit"] <= t["delay"])).any()
    opposite = np.r_[REV, 50][first]
    result = np.select([kill == 50, kill == first, kill == opposite], [0, 1, 2], default=3)
    assert not ((result == 3) & (valid.sum(1) == 2)).any()
    start = np.where(first == 50, 100, first * 2 + (lag > 64))
    when = t["when"]
    fastest = when.min(1)
    gun = np.where(fastest == 999, 20, 2 * when.argmin(1) + (fastest > 64))
    return dict(first=first, lag=lag, hp=hp, kill=kill, result=result, start=start, gun=gun)


def geometry(p):
    def norm(x):
        return np.linalg.norm(x, axis=-1)

    def eye(x):
        e = x[:, :, 14:17].copy()
        e[..., 2] += 64 - 18 * x[:, :, 11]
        return e

    def aim(x, recoil=0):
        yaw = np.deg2rad(x[:, :, 12] + recoil * x[:, :, 18])
        pitch = np.deg2rad(x[:, :, 13] + recoil * x[:, :, 17])
        return np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)

    def delta(x):
        e = eye(x)
        return e[:, V] - e[:, K]

    def focus(d, ray):
        def proj(v):
            a = (v * ray[:, K]).sum(2)
            dist = norm(np.cross(v, ray[:, K]))
            angle = np.rad2deg(np.arctan2(dist, a))
            return np.exp(-angle / 4), np.exp(-dist / 12) * (a > 0)

        h, f = proj(d)
        body = d.copy()
        body[:, :, 2] -= 19 - 4 * now[:, V, 11]
        a, b = proj(body)
        return np.maximum(h, a), np.maximum(f, b)

    now = p[:, -1]
    last = p[:, -4]  # four ticks ago
    prev = p[:, -3]  # two ticks ago
    d = delta(now)
    early = delta(last)
    sight = aim(now)
    old = aim(last)
    theta, miss = focus(d, sight)
    old_a, old_b = focus(d, old)
    base, _ = focus(early, old)
    pre, _ = focus(early, aim(p[:, -5]))
    recent, _ = focus(d, aim(prev))
    a, b = focus(d, aim(now, 2))
    # Current opposing geometry held fixed for the extrapolated turn.
    drift = 2 * sight - old
    ahead, fine = focus(d, drift / norm(drift)[..., None].clip(min=0.1))
    travel, lead = focus(d + 2 * (d - early), sight)

    def pack(*cols):
        return np.stack(cols, -1).astype("f")

    small = pack(
        a,
        b,
        theta,
        miss,
        theta - old_a,
        miss - old_b,
        theta - recent,
        base - old_a,
        base - pre,
        ahead,
        fine,
        travel,
        lead,
        theta * old_a,
        theta > old_a + 0.12,
        old_a > 0.5,
    )
    speed = norm((eye(now) - eye(last))[:, :, :2]) / 16
    prior = norm((eye(last) - eye(p[:, -5]))[:, :, :2]) / 16
    wait = np.nan_to_num(clocks(now))
    actor = pack(
        (wait / 32).clip(0, 1),
        wait <= 1,
        (now[:, :, 2] * 20).clip(0, 2),
        (now[:, :, 5] / 6).clip(0, 2),
        speed,
        prior - speed,
        norm(sight - old) * 10,
        norm(sight - aim(prev)) * 10,
    )
    return small, actor


def main():
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(OUT / "reticleraw-local.npz") as f:
        np.testing.assert_array_equal(f["r"], t["r"])
        p = f["x"]
    assert np.array_equal(p[:, -1, :, 19] > 0, t["live"])
    for j in range(1, p.shape[1]):
        mask = ~np.isfinite(p[:, j, :, 19])
        p[:, j][mask] = p[:, j - 1][mask]
    p = np.nan_to_num(p)
    blocks = [geometry(q) for q in np.array_split(p, 16)]
    micro, actor = [np.concatenate(v) for v in zip(*blocks, strict=True)]
    assert np.isfinite(micro).all() and np.isfinite(actor).all()
    y = targets(t)
    print(np.bincount(y["result"]), np.bincount(y["gun"]), flush=True)
    print(
        "hp, fallback, instant",
        (y["hp"] > 0).sum(),
        ((y["hp"] == 0) & (y["lag"] < 999)).sum(),
        ((y["lag"] == t["delay"]) & (y["lag"] < 999)).sum(),
        flush=True,
    )
    np.savez(FILE, r=t["r"], micro=micro, actor=actor, **y)


if __name__ == "__main__":
    main()
