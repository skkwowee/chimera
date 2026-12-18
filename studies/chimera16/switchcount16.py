"""Count identifiable changes in the nearest visible aim target in sampled history."""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1][:n, -3:]
    side = np.arange(10) // 5
    seen = np.load(OUT / "pastview-local.npz")["possible"][:n, -3:] & (side[:, None] != side)
    angle = np.stack([degrees(x) for x in h.transpose(1, 0, 2, 3)], 1)
    target = np.where(seen, angle, 999).argmin(-1)
    damage = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[:n, ..., 0]
    rows = []
    for rule, eligible in [
        ("current", seen.any(3).all(1) & (seen[:, -1].sum(2) >= 2)),
        ("continuous", seen.all(1).sum(2) >= 2),
    ]:
        r, a = np.where(eligible)
        x, y, z = target[r, :, a].T
        for name, mask in [
            ("stay", (x == y) & (y == z)),
            ("settle", (x != y) & (y == z)),
            ("return", (x == z) & (y != z)),
            ("other", (x != z) & (y != z)),
        ]:
            i, j, b = r[mask], a[mask], z[mask]
            hit = damage[i, j, b]
            rows.append(
                dict(
                    rule=rule,
                    pattern=name,
                    observations=len(i),
                    series=dev.series.iloc[i].nunique(),
                    hit_half=((hit > 0) & (hit <= 32)).sum(),
                    hit_one=((hit > 0) & (hit <= 64)).sum(),
                )
            )
    t = pd.DataFrame(rows)
    print(t)
    t.to_csv(OUT / "switchcount.csv", index=False)


if __name__ == "__main__":
    main()
