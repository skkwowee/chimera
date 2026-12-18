"""Pair outcomes when the current defender is hidden but paths might cross a held angle."""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1][:n]
    data = np.load(OUT / "approachray-local.npz")
    ix = data["ix"]
    ix = ix[ix < n]
    clock = np.load(DEST / "clock_local.npy")[ix]
    dist = np.linalg.norm(h[ix, -3:, 5:, :3] - clock[:, None, None, 1:], axis=-1)
    live = h[ix, -1, :, 5] > 0
    current = np.load(OUT / "pastview-local.npz")["possible"][ix, -1, :5, 5:]
    valid = live[:, :5, None] & live[:, None, 5:] & ~current
    guard = np.load(OUT / "guardray-local.npz")["possible"][ix, -1, :, 0, None]
    route, direct = data["possible"][: len(ix)].any(4).transpose(3, 0, 1, 2)
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[ix, :5, 5:, 0]
    hit = (gun > 0) & (gun <= 192)
    close = (dist[:, 0] - dist[:, -1] > 75) & (clock[:, :1] >= 1)
    rows = []
    for sample, subset in [("all", valid), ("approach", valid & close[:, None]), ("no_bomb_view", valid & ~guard)]:
        for name, mask in [
            ("route", route),
            ("direct", direct),
            ("guard", guard),
            ("route_only", route & ~direct),
            ("direct_only", direct & ~route),
            ("neither", ~direct & ~route),
        ]:
            use = subset & mask
            if not use.any():
                continue
            r, a, b = np.where(use)
            rows.append(
                dict(
                    sample=sample,
                    mode=name,
                    pairs=len(r),
                    windows=len(np.unique(r)),
                    series=dev.series.iloc[ix[r]].nunique(),
                    hits=hit[use].sum(),
                    rate=hit[use].mean(),
                    mean_distance=dist[r, -1, b].mean(),
                )
            )
    t = pd.DataFrame(rows)
    print(t.round(4).to_string(index=False))
    t.to_csv(OUT / "approachbins.csv", index=False)


if __name__ == "__main__":
    main()
