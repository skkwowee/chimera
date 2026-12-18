"""Describe alignment following one new exposure, using only pre-cutoff rotations."""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1][:n]
    side = np.arange(10) // 5
    seen = np.load(OUT / "pastview-local.npz")["possible"][:n, -4:] & (side[:, None] != side)
    r, a = np.where(~seen[:, :2].any((1, 3)) & (seen[:, 2].sum(2) == 1) & (h[:, -1, :, 5] > 0))
    b = seen[r, 2, a].argmax(1)
    start = h[:, -2].copy()
    angle = degrees(start)[r, a, b]
    start[:, :, 3:5] = h[:, -1, :, 3:5]
    end = degrees(start)[r, a, b]
    alive = h[r, -1, b, 5] > 0
    mutual = seen[r, 2, b, a]
    pred = np.load(OUT / "fallcredit-maps-local.npz")["pred"]
    win = dev.win.to_numpy()
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    tick = gun[r, a, b, 0]
    back = gun[r, b, a, 0]
    hit = (tick > 0) & (tick <= 64)
    hurt = (back > 0) & (back <= 64)
    ready = seen[r, -1, a, b] & (degrees(h[:, -1])[r, a, b] < 10)
    rows = []
    for name, group in [
        ("all", alive),
        ("mutual", alive & mutual),
        ("oneway", alive & ~mutual),
        ("ready", alive & ready),
        ("away", alive & ~ready),
    ]:
        for label, mask in [
            ("aligned", angle < 10),
            ("turned", (angle >= 10) & (angle - end >= 10)),
            ("other", (angle >= 10) & (angle - end < 10)),
        ]:
            ix = group & mask
            u = r[ix]
            team = side[a[ix]]
            rows.append(
                dict(
                    group=name,
                    response=label,
                    actors=len(u),
                    windows=len(np.unique(u)),
                    series=dev.series.iloc[u].nunique(),
                    median_start=np.median(angle[ix]),
                    median_end=np.median(end[ix]),
                    hit=hit[ix].sum(),
                    hurt=hurt[ix].sum(),
                    wins=(win[u] != team).sum(),
                    expected_wins=np.where(team == 0, pred[u], 1 - pred[u]).sum(),
                )
            )
    table = pd.DataFrame(rows)
    assert table.actors.sum() == 3 * alive.sum()
    print(table.round(3).to_string(index=False))
    table.to_csv(OUT / "firstturn.csv", index=False)


if __name__ == "__main__":
    main()
