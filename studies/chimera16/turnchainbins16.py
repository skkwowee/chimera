"""Compare nearby and distant teammates after the same potential sight onset.
Positions fixed at onset. Angular changes use only historical frames.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(d.win[:n], dev.win)
    old = h[:n, -2]
    eye = old[..., :3].copy()
    eye[..., 2] += 64 - 18 * old[..., 11]
    body = old[..., :3].copy()
    body[..., 2] += 45 - 14 * old[..., 11]
    diff = body[:, None] - eye[:, :, None]
    distance = np.linalg.norm(diff, axis=-1).clip(min=1)
    unit = diff / distance[..., None]

    def angle(t):
        yaw, pitch = np.deg2rad(h[:n, t, :, 3:5]).transpose(2, 0, 1)
        view = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
        return np.rad2deg(np.arccos((unit * view[:, :, None]).sum(3).clip(-1, 1)))

    start = angle(-2)
    turn = start - angle(-1)

    seen = np.load(OUT / "pastview-local.npz")["possible"][:n]
    live = old[..., 5] > 0
    side = np.arange(10) // 5
    valid = live[:, None, :] & live[:, :, None] & (side[:, None] != side)
    r, a, b = np.where(valid & seen[:, -2] & ~seen[:, -3])
    ids = np.arange(10)
    responders = (side == a[:, None] // 5) & (ids != a[:, None]) & (h[r, -1, :, 5] > 0)
    hidden = ~seen[r, -3:-1, :, b].any(1)
    separation = np.linalg.norm(old[r, :, :3] - old[r, a, None, :3], axis=2)
    candidates = responders & hidden
    contact = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -2:].any(1)
    blocked = ~np.load(OUT / "sightpast-local.npy", mmap_mode="r")[r, -2:, :, b].any((1, 3))
    clean = ~(contact[r, :, b] | contact[r, b, :])
    eligible = candidates & blocked & clean
    theta = start[r, :, b]
    change = turn[r, :, b]
    radius = np.log(distance[r, :, b])
    rows = []
    for label, mask in (
        ("unseen_at_onset", candidates),
        ("unseen_both", candidates & ~seen[r, -1, :, b]),
        ("occluded_clean", eligible),
    ):
        for match in ("all", "angle", "angle_range"):
            gap = abs(theta[:, :, None] - theta[:, None, :])
            space = abs(radius[:, :, None] - radius[:, None, :])
            pair = mask[:, :, None] & mask[:, None, :] & (separation[:, :, None] + 300 <= separation[:, None, :])
            if match != "all":
                pair &= gap <= 15
            if match == "angle_range":
                pair &= space <= np.log(1.5)
            g = np.flatnonzero(pair.any((1, 2)))
            cost = separation[:, :, None] - separation[:, None, :] if match == "all" else gap + 20 * space
            i, j = np.divmod(np.where(pair, cost, np.inf)[g].reshape(len(g), 100).argmin(1), 10)
            assert pair[g, i, j].all()
            x, y = change[g, i], change[g, j]
            by = pd.Series(x - y).groupby(dev.series.to_numpy()[r[g]]).mean()
            rows.append(
                dict(
                    subset=label,
                    match=match,
                    events=len(g),
                    windows=np.unique(r[g]).size,
                    series=len(by),
                    positive_series=(by > 0).sum(),
                    near_distance=np.median(separation[g, i]),
                    far_distance=np.median(separation[g, j]),
                    near_angle=theta[g, i].mean(),
                    far_angle=theta[g, j].mean(),
                    near_gain=x.mean(),
                    far_gain=y.mean(),
                    difference=(x - y).mean(),
                    near_15=(x >= 15).sum(),
                    far_15=(y >= 15).sum(),
                )
            )
    frame = pd.DataFrame(rows)
    print(frame.round(3).to_string(index=False))
    frame.to_csv(Path(__file__).parent / "development" / "turnchainbins.csv", index=False)


if __name__ == "__main__":
    main()
