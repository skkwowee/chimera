"""When two enemies are visible, does a teammate covering one predict a turn toward the other?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    h = development()[1][: len(dev), -9:]
    ids = np.arange(10)
    sight = np.load(OUT / "pastview-local.npz")["possible"][: len(dev)] & (ids[:, None] // 5 != ids // 5)
    r, t, c = np.where((sight[:, :-1].sum(3) == 2) & (h[:, 1:, :, 5] > 0))
    opponents = np.where(sight[r, t, c])[1].reshape(-1, 2)
    coverage = sight[r, t].sum(1)
    helpers = np.take_along_axis(coverage, opponents, 1) - 1
    pick = (helpers > 0).sum(1) == 1
    r, t, c, opponents, helpers = (z[pick] for z in (r, t, c, opponents, helpers))
    i = np.arange(len(r))
    targets = opponents[i[:, None], np.argsort(helpers, axis=1)]
    eye = h[r, t, c, :3].copy()
    eye[:, 2] += 64 - 18 * h[r, t, c, 11]
    body = h[r[:, None], t[:, None], targets, :3].copy()
    body[:, :, 2] += 45 - 14 * h[r[:, None], t[:, None], targets, 11]
    bearing = body - eye[:, None]
    dist = np.linalg.norm(bearing, axis=2).clip(min=1)
    bearing /= dist[:, :, None]

    def error(offset):
        yaw, pitch = np.deg2rad(h[r, t + offset, c, 3:5]).T
        look = np.column_stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
        return np.rad2deg(np.arccos((bearing * look[:, None]).sum(2).clip(-1, 1)))

    current = error(0)
    gain = current - error(1)
    difference = gain[:, 0] - gain[:, 1]
    equal = abs(current[:, 0] - current[:, 1]) <= 5
    similar = abs(np.log(dist[:, 0] / dist[:, 1])) <= np.log(1.5)
    rows = []
    for name, mask in (
        ("all", r >= 0),
        ("angle", equal),
        ("angle_range", equal & similar),
        ("separated", equal & similar & (np.linalg.norm(bearing[:, 0] - bearing[:, 1], axis=1) > 0.17)),
    ):
        win = pd.Series(difference[mask]).groupby(r[mask]).mean()
        by = win.groupby(dev.series.to_numpy()[win.index.to_numpy(dtype=int)]).mean()
        rows.append(
            dict(
                scope=name,
                events=mask.sum(),
                windows=len(win),
                series=len(by),
                positive_series=(by > 0).sum(),
                uncovered_error=current[mask, 0].mean() if mask.any() else None,
                covered_error=current[mask, 1].mean() if mask.any() else None,
                turn_difference=win.mean(),
                uncovered_turns=(difference[mask] > 1).sum(),
                covered_turns=(difference[mask] < -1).sum(),
            )
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "divided.csv", index=False)


if __name__ == "__main__":
    main()
