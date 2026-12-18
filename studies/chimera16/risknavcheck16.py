"""Audit directed length jumps and compare similarly distant teammates."""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1]
    nav = np.load(OUT / "retakeprogress-local.npz")
    risk = np.load(OUT / "risknav-local.npz")
    np.testing.assert_array_equal(nav["ix"], risk["ix"])
    ix = nav["ix"][nav["ix"] < n]
    live = h[ix, -1, 5:, 5] > 0
    length = nav["length"][: len(ix)]
    valid = nav["trusted"][: len(ix)]
    elapsed = np.load(DEST / "clock_local.npy")[ix, 0]
    rows = []
    for lag in (1, 2):
        motion = np.diff(h[ix, -1 - 2 * lag :, 5:, :3], axis=1)
        travel = np.linalg.norm(motion, axis=-1).sum(1)
        error = abs(length[:, 2 - lag] - length[:, 2]) - travel
        mask = live & valid[:, 2 - lag] & valid[:, 2] & (elapsed[:, None] >= lag)
        maps = dev.iloc[ix]["map"].to_numpy()
        for name in ["all", *np.unique(maps)]:
            use = mask if name == "all" else mask & (maps[:, None] == name)
            rows.append(
                dict(
                    seconds=lag,
                    map=name,
                    slots=use.sum(),
                    above100=(error[use] > 100).sum(),
                    above250=(error[use] > 250).sum(),
                    short_jump=((error[use] > 100) & (travel[use] < 50)).sum(),
                    largest=error[use].max(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "risknavjump.csv", index=False)
    cost = risk["cost"][: len(ix)]
    x = length[:, -1]
    ok = live & valid[:, -1]
    close = abs(x[:, :, None] - x[:, None, :]) <= 300
    near = ok[:, :, None] & ok[:, None, :] & close
    dist = np.load(OUT / "retakelabel-local.npy")[ix]
    dead = np.load(OUT / "outcomes-local.npz")["when"][ix, 5:] > 0
    diff = dist[:, 0] - dist[:, -1]
    advance = (diff >= 250) & ~dead
    missing = ~np.isfinite(diff) & ~dead
    view = np.load(OUT / "pastview-local.npz")["possible"][ix, -1, :5, 5:].any(1)
    rows = []
    for j, name in enumerate(["geometry", "sight", "turned", "recent", "other", "fixed"]):
        gap = cost[:, :, j, None] - cost[:, None, :, j]
        for key, flag in [("all", near), ("hidden", near & ~view[:, :, None] & ~view[:, None, :])]:
            r, a, b = np.where(flag & (gap >= 125))
            if not len(r):
                continue
            for who, k in [("more", a), ("less", b)]:
                rows.append(
                    dict(
                        model=name,
                        sample=key,
                        member=who,
                        pairs=len(r),
                        windows=len(np.unique(r)),
                        distance=x[r, k].mean(),
                        cost=cost[r, k, j].mean(),
                        advance=advance[r, k].sum(),
                        dead=dead[r, k].sum(),
                        missing=missing[r, k].sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "risknavpairs.csv", index=False)


if __name__ == "__main__":
    main()
