"""Feldspar. Directed teammate support before the first wound.

Inputs through pause only. Assume teammates share telemetry. Aim
horizontal probes from the possible recipient at the pause, then
test access for both players at -32, -16 and now, and from a
quarter second of extrapolated movement. Blocked translations stay
at the current position. These static probes ignore smoke. They
do not locate enemies or measure knowledge. Check movement with
reverse projection and aim with mirrored yaw history. Shuffle
only the supporting teammate features among alternatives.

Targets use the first unique opposing gun damage after the pause,
only if received on this side. Find the earliest different ally
to damage that shooter by gun strictly later within two seconds
of that first wound. Tie, absence and all other encounters are
null. Split by whether that helper kills the shooter with a gun
and, if so, whether avenging the initial victim. Also split by
helper survival to the same deadline or earlier round end.
"""

from pathlib import Path

import numpy as np
from dolomitenet16 import dense
from feldsparbank16 import OUT
from feldsparbank16 import load as source
from history16 import development
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import eye

BANK = OUT / "feldsparpair-local.npz"


def load():
    z = source()
    with np.load(BANK) as f:
        for k in ("r", "tick", "side"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    return z


def labels(z):
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    received = (z["code"] // 6 % 2) == 1
    victim = np.where(received, z["code"] // 36, 5)
    case = np.full(len(lo), 150)
    help_lag, end, loss = np.full((3, len(lo)), 999)
    for h in np.flatnonzero(received):
        _, tick, a, b, w, k, hp = raw[lo[h] : hi[h]].T
        dt = tick - z["tick"][h]
        ally = z["side"][h]
        v = victim[h] + 5 * ally
        gun = (w == 1) & (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        damage = gun & (k == 0) & (hp > 0)
        t = z["delay"][h]
        shooter = np.unique(a[damage & (dt == t) & (b == v)]).item()
        valid = (dt > t) & (dt <= t + 128)
        hit = valid & damage & (b == shooter) & (a != v)
        when = dt[hit].min(initial=999)
        names = np.unique(a[hit & (dt == when)])
        if len(names) != 1:
            continue
        who = names.item()
        assert who // 5 == ally and who != v
        help_lag[h] = when
        end[h] = dt[valid & gun & (k == 1) & (a == who) & (b == shooter)].min(initial=999)
        loss[h] = dt[valid & (k == 1) & (b == who)].min(initial=999)
        trade = z["helper"][h] == who % 5
        assert not trade or end[h] == z["fall"][h] < 999
        label = (int(end[h] < 999) + int(trade)) * 2 + int(loss[h] < 999)
        case[h] = (victim[h] * 5 + who % 5) * 6 + label
    print("injuries helpers labels", received.sum(), sum(case < 150), np.bincount(case[case < 150] % 6), flush=True)
    return dict(victim=victim, case=case, help_lag=help_lag, end=end, loss=loss)


def probe(z):
    lookup = dense(z, np.arange(len(z["g"])) + 1) - 1
    live = lookup >= 0
    group, u, v = np.where(live[:, :, None] & live[:, None, :] & ~np.eye(5, dtype=bool))
    a = lookup[group, u]
    b = lookup[group, v]
    p = z["past"][:, [0, 2, 4]]
    pos = eye(p.reshape(-1, 15)).reshape(len(p), 3, 3)
    yaw = np.deg2rad(p[:, :, 3])
    side = development()[0]["map"].to_numpy()[z["r"][group]]
    radius = np.repeat([180, 500, 1050], 5)
    shift = np.tile([-40, -14, 0, 14, 40], 3)
    ori = yaw[a, -1, None] + np.deg2rad(shift)
    points = (
        pos[a, -1, None] + np.stack([np.cos(ori), np.sin(ori), np.zeros_like(ori)], 2) * radius[None, :, None]
    ).astype("f")
    points[:, :, 2] -= 12
    sight = np.zeros((len(a), 5, 15), bool)
    for arena in np.unique(side):
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        rows = np.flatnonzero(side == arena)
        for part in range(0, len(rows), 8192):
            i = rows[part : part + 8192]
            goal = points[i].reshape(-1, 3)
            for order, actor in enumerate((a[i], b[i])):
                delta = pos[actor, 2] - pos[actor, 1]
                delta[:, 2] = 0
                for t in range(5):
                    x = pos[actor, min(t, 2)].copy()
                    if t > 2:
                        y = x + delta * (1 if t == 3 else -1)
                        ok = clear(scene, x, y)
                        x[ok] = y[ok]
                    flag = clear(scene, x.repeat(15, axis=0), goal).reshape(-1, 15)
                    if order == 0:
                        sight[i, t] = flag
                    else:
                        sight[i, t] &= flag
        del mesh, scene, tri
    gap = pos[a] - pos[b]
    distance = np.linalg.norm(gap, axis=2)
    relative = yaw[b] - yaw[a]
    bearing = np.arctan2(gap[:, :, 1], gap[:, :, 0]) - yaw[b]
    d = distance[:, -1]
    basic = np.c_[
        np.log1p(d) / 8,
        np.exp(-d / 400),
        (distance[:, 0] - d) / 100,
        (distance[:, 1] - d) / 50,
        np.cos(relative[:, -1]),
        np.cos(bearing[:, -1]),
        np.abs(gap[:, -1, 2]) / 150,
    ]
    weight = np.exp(-np.abs(shift) / 45)
    aim = points[:, None] - pos[b, :, None]
    angle = np.arctan2(aim[:, :, :, 1], aim[:, :, :, 0])

    def aligned(head):
        diff = angle - head[:, :, None]
        return np.exp(-12 * (1 - np.cos(diff))) * weight

    def summarize(x):
        return np.stack([x.mean(1), x.max(1)], 1)

    focus = aligned(yaw[b])
    now = focus[:, 2] * sight[:, 2]

    def drift(quality):
        past, mid, _ = (quality * sight[:, :3]).transpose(1, 0, 2)
        return np.c_[
            summarize(past),
            summarize(mid),
            summarize((now - past).clip(0)),
            summarize((now - mid).clip(0)),
            summarize(np.minimum(now, past)),
        ]

    def ahead(k):
        return np.c_[summarize(focus[:, 2] * sight[:, k]), summarize(focus[:, 2] * (sight[:, k] & ~sight[:, 2]))]

    extra = np.c_[sight[:, 2].mean(1), summarize(now), summarize(focus[:, 2]), sight[:, :2].mean(2)]
    print("links open", len(a), sight[:, 2].any(1).sum(), flush=True)
    return dict(
        group=group,
        u=u,
        v=v,
        basic=basic.astype("f"),
        extra=extra.astype("f"),
        drift=drift(focus).astype("f"),
        mirror=drift(aligned(2 * yaw[b, -1, None] - yaw[b])).astype("f"),
        ahead=ahead(3).astype("f"),
        back=ahead(4).astype("f"),
    )


def main():
    z = source()
    result = labels(z)
    result.update(probe(z))
    result.update({k: z[k] for k in ("r", "tick", "side")})
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(result)
            for k, v in result.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **result)


if __name__ == "__main__":
    main()
