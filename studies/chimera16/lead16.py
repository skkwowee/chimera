"""Compare forward and mirrored angular extrapolation on newly clear sightlines."""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import DEST, OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression


def wrap(x):
    return (x + 180) % 360 - 180


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    seen = np.load(OUT / "pastview-local.npz")["possible"]
    side = np.arange(10) // 5
    r, a, b = np.where(seen[:, -1] & ~seen[:, -2] & (side[:, None] != side))
    A = h[r, -1, a]
    B = h[r, -1, b]
    xy = h[r, -3:, b, :2] - A[:, None, :2]
    bearing = np.rad2deg(np.arctan2(xy[:, :, 1], xy[:, :, 0]))
    error = wrap(bearing[:, -1] - A[:, 3])
    past, change = wrap(np.diff(bearing, axis=1)).T
    hold = np.linalg.norm(A[:, :2] - h[r, -2, a, :2], axis=1) < 20
    move = np.linalg.norm(B[:, :2] - h[r, -2, b, :2], axis=1) > 40
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")[r, -1, a, 2] > 0
    shots = np.load(OUT / "fireclock-local.npz")["counts"][r, -1, a] > 0
    angles = degrees(h[:, -1])
    cur = angles[r, a, b]
    prior = degrees(h[:, -2])[r, a, b]
    base = np.column_stack(
        [
            np.exp(-cur / 5),
            np.exp(-abs(error) / 5),
            np.exp(-angles[r, b, a] / 5),
            np.exp(-prior / 5),
            np.exp(-abs(change) / 5),
            abs(change) / 90,
            hold,
            move,
            scope,
            shots,
            A[:, 7] / 5000,
            B[:, 7] / 5000,
            np.linalg.norm(A[:, :3] - B[:, :3], axis=1) / 2000,
            seen[r, -1, b, a],
        ]
    )
    ticks = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    t = ticks[r, a, b, 0]
    u = ticks[r, b, a, 0]
    y = (t > 0) & (t <= 32) & ((u == 0) | (t < u))
    rows = []
    for name, sign in (("static", 0), ("forward", 1), ("mirror", -1)):
        x = base
        if sign:
            align = np.exp(-abs(wrap(error + sign * 0.5 * change)) / 5)
            x = np.column_stack([base, align, align * hold * move, align * (past * change > 0)])
        for split in ("teams", "maps"):
            p = np.full(len(y), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                train = np.isin(r, tr)
                test = np.isin(r, te)
                if test.any():
                    p[test] = LogisticRegression(C=1, max_iter=300).fit(x[train], y[train]).predict_proba(x[test])[:, 1]
            assert np.isfinite(p[r < n]).all()
            for group, m in (
                ("all", r < n),
                ("hold_move", hold & move),
                ("sustained", hold & move & (change * past > 0)),
                ("reversed", hold & move & (change * past < 0)),
            ):
                use = m & (r < n)
                rows.append(
                    dict(
                        split=split,
                        mode=name,
                        group=group,
                        pairs=use.sum(),
                        wins=y[use].sum(),
                        brier=np.mean((p[use] - y[use]) ** 2),
                    )
                )
    table = pd.DataFrame(rows)
    print(table[table.split == "maps"].to_string(index=False))
    table.to_csv(OUT / "lead.csv", index=False)


if __name__ == "__main__":
    main()
