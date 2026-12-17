"""Compare changes in angular error to two opponents within the same observer-cut.

Hold the positions of observer and opponents fixed at t−0.5. A fire event
is a replay observation. Nothing here establishes whether it was audible.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts
from perception16 import channels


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
    live = h[:n, -1, :, 5] > 0
    side = np.arange(10) // 5
    valid = live[:, None, :] & live[:, :, None] & (side[:, None] != side)
    info = channels(h, True)
    contact = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -2:].any(1)
    clean = ~(contact | contact.swapaxes(1, 2))
    with np.load(OUT / "fireclock-local.npz") as data:
        shots = data["counts"][:n]
    loud = shots[:, -2] > 0
    records = []
    for name, hidden in (("unimpaired", ~info["unimpaired"][:n, 0]), ("wall", ~info["wall"][:n, 0])):
        for condition, allowed in (
            ("any", valid),
            ("no_damage", valid & clean),
            ("strict", valid & clean & ~info["wall"][:n, 1]),
        ):
            r, a = np.where((valid & hidden & loud[:, None, :]).any(2))
            z = (allowed & hidden)[r, a]
            quiet = ~loud[r] if condition != "strict" else ~shots[r].any(1)
            pair = (z & loud[r])[:, :, None] & (z & quiet)[:, None, :]
            theta = start[r, a]
            radius = np.log(distance[r, a])
            gap = abs(theta[:, :, None] - theta[:, None, :])
            space = abs(radius[:, :, None] - radius[:, None, :])
            for limit, ratio in ((15, 1.5), (5, 1.25)):
                eligible = pair & (gap <= limit) & (space <= np.log(ratio))
                cost = np.where(eligible, gap / limit + space / np.log(ratio), np.inf)
                g = np.flatnonzero(eligible.any((1, 2)))
                i, j = np.divmod(cost[g].reshape(len(g), 100).argmin(1), 10)
                assert eligible[g, i, j].all() and (i != j).all()
                x = turn[r[g], a[g], i]
                y = turn[r[g], a[g], j]
                series = pd.Series(x - y).groupby(dev.series.to_numpy()[r[g]]).mean()
                records.append(
                    dict(
                        hidden=name,
                        control=condition,
                        max_gap=limit,
                        max_ratio=ratio,
                        observers=len(g),
                        windows=np.unique(r[g]).size,
                        series=len(series),
                        positive_series=(series > 0).sum(),
                        start_gap=(theta[g, i] - theta[g, j]).mean(),
                        fire_degrees=x.mean(),
                        quiet_degrees=y.mean(),
                        difference=(x - y).mean(),
                        median=np.median(x - y),
                        fire_15=(x >= 15).sum(),
                        quiet_15=(y >= 15).sum(),
                        fire_only=((x >= 15) & (y < 15)).sum(),
                        quiet_only=((x < 15) & (y >= 15)).sum(),
                    )
                )
    table = pd.DataFrame(records)
    print(table.round(3).to_string(index=False))
    table.to_csv(Path(__file__).parent / "development" / "shotturn.csv", index=False)


if __name__ == "__main__":
    main()
