"""Exact emission-time geometry for the last event per actor and
quarter-second window. Match alternate bearings inside the opening."""

import numpy as np
from crocoiteazuriteduel16 import degrees
from crocoitebondscore16 import OUT
from crocoitehambergitelocal16 import FILE as LOCAL
from crocoitekornerupineraw16 import FILE as RAW
from crocoitekornerupineraw16 import ROOT, sample

FILE = ROOT / "crocoitekornerupineevents-local.npz"


def latest(z, s):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, src, _, gun, kind, _ = f["events"].T
    base = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    result = []
    for ok in ((kind == 2) & (gun == 1), kind == 3):
        k = ok & (src >= 0)
        keys = np.sort((100 * r[k].astype(np.int64) + src[k]) * 10**7 + t[k])
        offsets = []
        for end in (0, 16, 32):
            ix = np.searchsorted(keys, base + end, "right") - 1
            dt = keys[ix] - base
            offsets.append(np.where((ix >= 0) & (dt > end - 16), dt, -100))
        result.append(np.stack(offsets, 1))
    return np.stack(result, 1)


def main():
    z = sample()
    with np.load(LOCAL) as a, np.load(RAW) as b, np.load(OUT / "demosound-local.npz") as f:
        q, u, s = a["q"], a["u"], a["s"]
        np.testing.assert_array_equal(b["s"], s)
        pose = b["x"]
        np.testing.assert_array_equal(b["off"], np.arange(-16, 33))
        np.testing.assert_allclose(pose[:, z["off"][1:] + 16], z["x"][s, 1:])
        available = f["available"][z["r"][s]].astype(bool)
    i = s[q]
    n = len(q)
    ids = np.arange(10)
    enemy = (ids // 5 != u[:, None] // 5) & (pose[q, -1, :, 5] > 0)
    view = np.zeros_like(enemy)
    for j in range(1, 9):
        x = z["x"][s, j]
        view |= z["view"][i, j - 1, u] & (degrees(x)[q, u] <= 45) & (x[q, u, 14, None] <= 0)
    times = latest(z, s)[q]
    yaw = np.deg2rad(pose[q, -1, u, 3])
    data = []
    for c in range(2):
        quiet = enemy & (times[:, c].max(1) == -100)
        for j in range(3):
            time = times[:, c, j]
            valid = (time > -100) & enemy
            row, src = np.where(valid)
            off = time[row, src] + 16
            loc = pose[q[row], off, :, :3]
            eye = pose[q[row], off, u[row], :3]
            vec = loc - eye[:, None]
            dist = np.linalg.norm(vec, axis=2)
            ang = np.arctan2(vec[:, :, 1], vec[:, :, 0]) - yaw[row, None]
            h = np.arange(len(src))
            idx = h, src
            gap = dist[idx]
            theta = ang[idx]
            ratio = np.abs(np.log((dist + 1) / (gap[:, None] + 1)))
            height = abs(vec[:, :, 2] - vec[idx][:, 2, None])
            # Match distance, elevation, forward alignment and recent sight
            # without using camera direction after the read.
            cost = (
                ratio
                + 0.45 * abs(np.cos(ang) - np.cos(theta[:, None]))
                + 0.002 * height
                + 0.75 * (view[row] != view[row, src, None])
            )
            alt = np.where(quiet[row], cost, np.inf).argmin(1)
            match = quiet[row, alt]
            strict = (
                match & (ratio[h, alt] <= np.log(1.5)) & (height[h, alt] <= 128) & (view[row, alt] == view[row, src])
            )
            endloc = pose[q[row], 16 + 16 * j, src, :3] - pose[q[row], 16 + 16 * j, u[row], :3]
            final = np.arctan2(endloc[:, 1], endloc[:, 0]) - yaw[row]
            data.append(
                np.c_[
                    row,
                    src,
                    np.full(len(row), c),
                    np.full(len(row), j),
                    off - 16,
                    gap,
                    theta,
                    alt,
                    dist[h, alt],
                    ang[h, alt],
                    match,
                    strict,
                    view[row, src],
                    final,
                ]
            )
    events = np.vstack(data)
    print(n, available.sum(), events.shape, events[:, 10:13].sum(0))
    np.savez(FILE, s=s, q=q, u=u, available=available, events=events)


if __name__ == "__main__":
    main()
