"""Validate shot angles against recorded same-tick victim identity, no future ticks."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    n = len(load_forecasts()[0])
    gun = np.load(OUT / "bulletpose-local.npy")
    hit = np.load(OUT / "spraypast-local.npy")
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    r, i = np.where((gun[:, :, 0] > 0) & (gun[:, :, 0] == hit[:, :, 0]))
    a = gun[r, i]
    j = hit[r, i, 1]
    t = 15 - (a[:, 0].astype(int) - 1) // 8
    z = fine[r, t]
    rival = (np.arange(10) // 5 != i[:, None] // 5) & (z[:, :, 5] > 0)
    idx = np.arange(len(r))
    good = rival[idx, j] & (rival.sum(1) >= 2) & (z[idx, i, 5] > 0)
    delta = z[:, :, :3] - a[:, None, 1:4]
    delta[:, :, 2] += 45
    unit = delta / np.linalg.norm(delta, axis=2, keepdims=True).clip(min=1)
    rows = []
    for label, pitch, yaw in [
        ("shot", a[:, 4], a[:, 5]),
        ("pose", z[idx, i, 4], z[idx, i, 3]),
        ("mirror", a[:, 4], -a[:, 5]),
    ]:
        p, y = np.deg2rad(pitch), np.deg2rad(yaw)
        f = np.c_[np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)]
        err = np.rad2deg(np.arccos((unit * f[:, None, :]).sum(2).clip(-1, 1)))
        selected = np.where(rival, err, 999).argmin(1)
        for split, mask in [("scored", r < n), ("extra", r >= n)]:
            use = mask & good
            if not use.any():
                continue
            rows.append(
                dict(
                    split=split,
                    model=label,
                    hits=use.sum(),
                    accuracy=(selected[use] == j[use]).mean(),
                    median_error=np.median(err[idx, j][use]),
                    within10=(err[idx, j][use] <= 10).mean(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "bulletcheck.csv", index=False)


if __name__ == "__main__":
    main()
