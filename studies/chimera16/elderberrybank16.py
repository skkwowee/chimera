"""Elderberry. Kill-clock movement, turn, discharge and subsequent fate.

Collect anonymous directional packets in four 125 ms bins ending at the
kill. Use linearly interpolated listener/emitter positions and the
listener's yaw at forecast. Suppress a bin and type with another friendly
source in range. Compute history in first-person axes for every player.
Gunfire and step radii are proxies. These are spectator forecasts.

At +32 ticks predict live posture or unavailable, which includes ended
rounds. Move uses the largest forward or lateral component if at least
35 units. Turn requires 15 degrees, using wrapped final yaw. Subsequent
labels cover ticks +33..128. The first exchange between an actor and
an opponent need not be the first on the map. Future samples and logs
enter only labels. Fates as of +128 or round end include safe kill,
kill followed by death, death without kill and neither. A player dead
or without a sample at +32 gets a separate outcome.
"""

import numpy as np
from dahliagrid16 import OFF, grid
from dahlianet16 import OUT, K, V, load
from salalbank16 import geometry

BANK = OUT / "elderberrybank-local.npz"
U = np.arange(10)


def wrap(x):
    return (x + 180) % 360 - 180


def local(v, yaw):
    c = np.cos(np.deg2rad(yaw))
    s = np.sin(np.deg2rad(yaw))
    return np.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)


def motion(old, cur):
    yaw = old[:, :, 3]
    delta = wrap(cur[:, :, 3] - yaw)
    drift = local(cur[:, :, :2] - old[:, :, :2], yaw)
    a, b = drift.transpose(2, 0, 1)
    move = np.select(
        [np.maximum(abs(a), abs(b)) < 35, abs(a) >= abs(b)], [0, np.where(a > 0, 1, 2)], default=np.where(b > 0, 3, 4)
    )
    turn = np.where(abs(delta) < 15, 0, np.where(delta > 0, 1, 2))
    return turn, move


def make(z, x):
    n = len(x)
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    packets = np.zeros((n, 10, 4, 2, 4), "f")
    bounds = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    shot, injury, kill, death = np.full((4, n, 10), 129, dtype=int)
    duel = np.full((n, 50), 129, dtype=int)
    for j, (l, h) in enumerate(zip(*bounds, strict=True)):
        _, tick, a, b, gun, k, hp = ev[l:h].T
        dt = tick - z["tick"][j]
        legal = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (gun > 0)
        hit = legal & (hp > 0) & (k == 0)
        fire = (a >= 0) & (k == 2) & (gun > 0)
        step = (a >= 0) & (k == 3)
        for dest, slot, mask in [
            (shot, a, fire),
            (injury, b, hit),
            (kill, a, legal & (k == 1)),
            (death, b, (b >= 0) & (k == 1)),
            (duel, 5 * a + b % 5, hit),
        ]:
            q = (dt > 0) & (dt <= 128) & mask
            if dest is kill or dest is death or dest is duel:
                q &= dt > 32
            np.minimum.at(dest[j], slot[q], dt[q])
        sel = (dt > -32) & (dt <= 0) & (fire | step)
        if not sel.any():
            continue
        t = dt[sel]
        who = a[sel]
        right = np.where(t <= -16, 1, 3)
        left = np.where(t <= -16, 0, 1)
        old = x[j, left, :, :3]
        now = x[j, right, :, :3]
        pos = now + (now - old) * (t - OFF[right])[:, None, None] / 16
        v = pos[np.arange(len(t)), who, None] - pos
        rel = wrap(np.degrees(np.arctan2(v[:, :, 1], v[:, :, 0])) - x[j, 3, :, 3])
        sector = np.floor((rel + 45) / 90).astype(int) % 4
        near = (np.linalg.norm(v, axis=-1) <= np.where(fire[sel, None], 2000, 1100)) & (who[:, None] != U)
        code = (((t + 31) // 8)[:, None] * 10 + U) * 2 + fire[sel, None]
        friend = near & (who[:, None] // 5 == U // 5)
        take = near & (np.bincount(code[friend], minlength=80)[code] == 0)
        freq = np.bincount((code * 4 + sector)[take], minlength=320)
        packets[j] = (freq > 0).reshape(4, 10, 2, 4).transpose(1, 0, 2, 3)
    np.testing.assert_array_equal(packets[:, :, 2:].max(-1), z["packets"][:, :, :, 4:])
    cur = x[:, 3]
    later = x[:, 7]
    assert OFF[7] == 32
    live = z["live"]
    ok = (later[:, :, 5] > 0) & live
    turn, move = motion(cur, later)
    action = np.where(ok, 5 * turn + move, 15)
    deathonly = death <= 128
    killed = kill <= 128
    state = np.where(ok, killed.astype(int) + deathonly * 2, 4)
    focus = geometry(z["frame"], x[:, 7:8], np.arange(n), z["seconds"][:, None] + 0.5)[:, 0]
    openline = focus[:, V, K, 3] > 0
    score = np.where(openline, focus[:, V, K, 4], -1).reshape(n, 10, 5)
    target = np.where(score.max(2) > 0, score.argmax(2), 5)
    inplay = np.where((shot <= 32) & (shot <= injury), 0, np.where(injury <= 32, 1, 2))
    return dict(
        kills=z["kills"],
        packet=packets,
        action=action,
        state=state,
        aim=target,
        first=inplay,
        duel=duel,
        kill=kill,
        death=death,
        shot=shot,
        injury=injury,
    )


def main():
    z = load()
    x = grid(z)
    fields = make(z, x)
    if BANK.exists():
        with np.load(BANK) as f:
            for k, a in fields.items():
                np.testing.assert_array_equal(f[k], a)
    else:
        np.savez(BANK, **fields)
    print("actions", np.bincount(fields["action"][z["active"][:, None] & z["live"]]), flush=True)


if __name__ == "__main__":
    main()
