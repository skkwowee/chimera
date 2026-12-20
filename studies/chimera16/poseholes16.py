"""Measure missing intermediate positions in the last second of live player history."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j = np.where(h[:, -1, :, 5] > 0)
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, -9:, j]
    holes = pose[:, :, 5] <= 0
    assert not holes[:, ::4].any() and not pose[holes].any()
    missing = holes.any(1)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:, j]
    quiet = ~fire.any(1) & (h[r, -3, j, 5] == h[r, -1, j, 5])
    speed = np.linalg.norm(np.diff(pose[:, :, :2], axis=1), axis=2).max(1) * 8
    tick = np.load(OUT / "delayreply-local.npy", mmap_mode="r")[r, j, 0]
    rows = []
    for split, mask in dict(scored=r < n, extra=r >= n).items():
        for scope, m in dict(all=mask, quiet=mask & quiet).items():
            take = m & missing
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    n=m.sum(),
                    affected=take.sum(),
                    samples=holes[m].sum(),
                    series=d.series.iloc[r[take]].nunique(),
                    injuries=((tick[take] > 0) & (tick[take] <= 64)).sum(),
                    peak_speed=speed[take].max(initial=0),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "poseholes.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
