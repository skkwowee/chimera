"""Compare newly visible pairs matched on current alignment, firing, and scope.

Each pre-aligned link can match only one other link without replacement.
Both directions use firearm damage after cutoff. Ties do not count as wins.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import DEST, OUT, development, load_forecasts
from scipy.optimize import linear_sum_assignment


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    vis = np.load(OUT / "pastview-local.npz")["possible"][:n]
    side = np.arange(10) // 5
    r, a, b = np.where(vis[:, -1] & ~vis[:, -2] & (side[:, None] != side))
    prev = degrees(h[:n, -2])[r, a, b]
    cur = degrees(h[:n, -1])[r, a, b]
    near = prev <= 5
    fired = np.load(OUT / "fireclock-local.npz")["counts"][r, -1, a] > 0
    scoped = np.load(DEST / "observed_local.npy", mmap_mode="r")[r, -1, a, 2] > 0
    dist = np.linalg.norm(h[r, -1, a, :3] - h[r, -1, b, :3], axis=1)
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    ticks = np.where(gun[r, a, b, 0] > 0, gun[r, a, b, 0], 999)
    reverse = np.where(gun[r, b, a, 0] > 0, gun[r, b, a, 0], 999)
    win = (ticks <= 32) & (ticks < reverse)
    lose = (reverse <= 32) & (reverse < ticks)
    tied = (ticks <= 32) & (ticks == reverse)
    rows = []
    for name, mask in (("all", r >= 0), ("central", cur <= 5)):
        x = np.flatnonzero(mask & near)
        y = np.flatnonzero(mask & ~near)
        gap = abs(cur[x, None] - cur[y])
        ratio = abs(np.log(dist[x, None] / dist[y]))
        allowed = (fired[x, None] == fired[y]) & (scoped[x, None] == scoped[y]) & (gap <= 0.5) & (r[x, None] != r[y])
        for tag, ok in (
            ("raw", None),
            ("matched", allowed),
            ("strict", allowed & (ratio <= np.log(1.5)) & (side[a[x, None]] == side[a[y]])),
        ):
            if ok is None:
                left, right = x, y
            else:
                p, q = linear_sum_assignment(np.where(ok, gap + 0.01 * ratio, 1e5))
                keep = ok[p, q]
                left, right = x[p[keep]], y[q[keep]]
                assert len(left) == len(np.unique(right)) and len(left) > 0
                np.testing.assert_array_equal(fired[left], fired[right])
                np.testing.assert_array_equal(scoped[left], scoped[right])
            for prior, index in (("aligned", left), ("other", right)):
                rows.append(
                    dict(
                        sample=name,
                        matching=tag,
                        prior=prior,
                        links=len(index),
                        windows=np.unique(r[index]).size,
                        series=dev.series.iloc[r[index]].nunique(),
                        current_angle=cur[index].mean(),
                        fired=fired[index].sum(),
                        scoped=scoped[index].sum(),
                        first=win[index].sum(),
                        reverse=lose[index].sum(),
                        tied=tied[index].sum(),
                        neither=(~(win | lose | tied))[index].sum(),
                        rate=win[index].mean(),
                    )
                )
    t = pd.DataFrame(rows)
    assert (t.links == t["first"] + t.reverse + t.tied + t.neither).all()
    print(t.round(4).to_string(index=False))
    t.to_csv(Path(__file__).parent / "development" / "preaimbins.csv", index=False)


if __name__ == "__main__":
    main()
