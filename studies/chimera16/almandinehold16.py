"""Almandine. Reproject geometry with old and substituted angles.

Freeze the view at +32 or replace subsequent yaw and pitch changes
with those of a surviving teammate where possible. Keep positions,
damage, firing, ammo, stance, smoke, flash and scope. Recompute
screen, aim and report sectors. Last sample used is +64.
"""

import numpy as np
from almandinebank16 import OUT, load, source
from competition16 import degrees
from dahliagrid16 import grid
from gapfresh16 import rotate
from perception16 import frame
from sapphireview16 import signals

BANK = OUT / "almandinehold-local.npz"


def adjusted(z, track, raw, mode):
    x = track.copy()
    angles = x[:, :, :, 3:5]
    origin = angles[:, 4:5]
    if mode == "held":
        angles[:, 5:] = origin
    if mode == "other":
        delta = angles[:, 5:] - origin
        alt = rotate(z["live"])
        replacement = np.take_along_axis(delta, alt[:, None, :, None], axis=2)
        angles[:, 5:] = origin + replacement
        angles[:, 5:, :, 0] = (angles[:, 5:, :, 0] + 180) % 360 - 180
        angles[:, 5:, :, 1] = angles[:, 5:, :, 1].clip(-89, 89)
    idx = np.flatnonzero(z["active"])
    geom = z["geom"].copy()
    for j, col in enumerate([6, 8]):
        cur = x[idx, col]
        g = geom[idx, j]
        good = cur[:, :, 5] > 0
        valid = good[:, :, None] & good[:, None, :] & ~np.eye(10, dtype=bool)
        open_ = frame(cur, cur[:, :, 10] > 0)[1] & (g[..., 1] > 0) & (g[..., 2] == 0) & (cur[:, :, 14, None] <= 0)
        aim = degrees(cur)
        g[..., 3] = open_
        g[..., 4] = np.exp(-aim / 15) * valid
        g[..., 5] = np.exp(-aim / 4) * valid
        g[..., 6] = g[..., 4] * open_
        g[..., 7] = g[..., 0] * open_
        geom[idx, j] = g
    t = dict(r=z["r"][idx], tick=z["tick"][idx], age=np.full(len(idx), 32))
    signals(t, raw, x[idx])
    packet = np.zeros_like(z["packet"])
    packet[idx] = t["notes"][:, :, :, :4][:, :, :, ::-1].transpose(0, 1, 3, 2, 4)
    np.testing.assert_array_equal(packet.any(4), z["packet"].any(4))
    return dict(geom=geom, packet=packet, past=x[:, [4, 6, 7, 8]], x=x[:, [6, 8]])


def main():
    z, _ = load()
    orig, _ = source()
    track = grid(orig)[:, 3:12]
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    info = dict(kills=z["kills"])
    for mode in ("actual", "held", "other"):
        values = adjusted(z, track, raw, mode)
        for k, v in values.items():
            if mode == "actual":
                np.testing.assert_array_equal(v, z[k])
            else:
                info[f"{mode}_{k}"] = v
        print(mode, "screen", values["geom"][:, 1, :, :, 3].sum(), flush=True)
    if BANK.exists():
        with np.load(BANK) as f:
            for name, v in info.items():
                np.testing.assert_array_equal(v, f[name])
    else:
        np.savez(BANK, **info)


if __name__ == "__main__":
    main()
