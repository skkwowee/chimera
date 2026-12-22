"""Yarrow. Rebuild the spectator snapshot half a second after a gun kill.

Development only. Require the original ten-slot roster to remain
unchanged through +32, one death from tick zero through +32 and the
round still live. Kill-time weapon names, helmets, navigation and route
projections remain fixed. Update poses, sight, smoke, flash, opposing
damage and source-anonymous bearing sectors through +32. Predict the
yaw change another half second later. Neither direction includes
turns smaller than 12 or larger than 150 degrees, missing positions,
deaths and round end before that sample. The +64 sample is a label only.
"""

import numpy as np
from dahliagrid16 import grid
from salalbank16 import geometry
from sapphireview16 import signals
from xenotimenet16 import OUT
from xenotimenet16 import load as source

BANK = OUT / "yarrowbank-local.npz"


def build(z):
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    x = grid(z)[:, 3:12]
    last = x[:, 4]
    live = z["live"]
    good = ((x[:, :5, :, 5] > 0) == live[:, None]).all((1, 2))
    keep = z["active"] & good & (z["remaining"] > 32)
    tick = z["tick"] + 32
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    damage = np.zeros((len(x), 50, 4), "f")
    history = np.zeros((len(x), 10, 4, 4), "f")
    for j in np.flatnonzero(keep):
        _, at, a, b, weapon, k, hp = raw[lo[j] : hi[j]].T
        age = tick[j] - at
        if ((k == 1) & (age >= 0) & (age <= 32)).sum() != 1:
            keep[j] = False
            continue
        prior = (a >= 0) & (age >= 0) & (age < 32)
        g = prior & (weapon > 0)
        hit = g & (b >= 0) & (a // 5 != b // 5) & (hp > 0) & (k == 0)
        col = 3 - age // 8
        for channel, (ok, who) in enumerate([(g & (k == 2), a), (prior & (k == 3), a), (hit, a), (hit, b)]):
            history[j, who[ok], col[ok], channel] = 1
        np.add.at(damage[j], (a[hit] * 5 + b[hit] % 5, col[hit]), hp[hit] / 100)
    now = z["seconds"] + 0.5
    poses = x[:, [2, 4]]
    ix = np.flatnonzero(keep)
    print("rows", len(ix), flush=True)
    geom = np.zeros_like(z["geom"])
    geom[ix] = geometry(z["frame"], poses[ix], ix, now[ix, None] + np.array([-0.25, 0]))
    u = dict(r=z["r"][ix], tick=tick[ix], age=np.full(len(ix), 32))
    signals(u, raw, np.concatenate([x[ix, :4], x[ix, :5]], axis=1))
    packet = np.zeros_like(z["packet"])
    packet[ix] = u["notes"][:, :, :, :4][:, :, :, ::-1].transpose(0, 1, 3, 2, 4)
    packets = np.zeros_like(z["packets"])
    packets[:, :, :, :4] = history[:, :, 2:]
    packets[:, :, :, 4:] = packet[:, :, 2:].any(-1)
    after = x[:, 8]
    avail = (after[:, :, 5] > 0) & (np.linalg.norm(after[:, :, :3], axis=2) > 1) & (z["remaining"][:, None] >= 64)
    angle = (after[:, :, 3] - last[:, :, 3] + 180) % 360 - 180
    turn = 1 + (np.sign(angle) * (np.abs(angle) >= 12) * (np.abs(angle) <= 150) * avail).astype(int)
    print("turns", np.bincount(turn[keep[:, None] & live]), flush=True)
    return dict(
        kills=z["kills"],
        active=keep,
        tick=tick,
        seconds=now,
        remaining=z["remaining"] - 32,
        x=poses,
        geom=geom,
        past=x[:, [0, 2, 3, 4]],
        packet=packet,
        packets=packets,
        history=history,
        damage=damage[:, :, 2:],
        hits=damage,
        plant=last[:, :, 13].max(1) > 0,
        turn=turn,
    )


def load():
    z, v = source()
    with np.load(BANK) as f:
        np.testing.assert_array_equal(z["kills"], f["kills"])
        z.update(dict(f))
    return z, v


if __name__ == "__main__":
    z, _ = source()
    info = build(z)
    if BANK.exists():
        with np.load(BANK) as f:
            for name, v in info.items():
                np.testing.assert_array_equal(v, f[name])
        print("bank verified", flush=True)
    else:
        np.savez(BANK, **info)
