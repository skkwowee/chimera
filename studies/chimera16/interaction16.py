"""Check whether joint exchange effects equal the sum of separate feature exchanges."""

import numpy as np
import pandas as pd
from checkinterpret16 import scale
from history16 import OUT, development, load_forecasts
from trail16 import PAIRS


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    now = h[: len(dev), -1]
    i, j = np.array(PAIRS).T
    active = (now[:, i, 5] > 0) & (now[:, j, 5] > 0)
    near = np.linalg.norm(now[:, i, :3] - now[:, j, :3], axis=-1) <= 600
    rows = []
    for split in ["teams", "maps"]:
        v = np.load(OUT / f"trail-{split}-local.npy").astype(float)
        parts = np.load(OUT / f"rebuild-{split}-parts.npz")
        others = parts["tree"] + parts["now"] + parts["early"]
        p = scale((v.mean(0) + others[:, None, None]) / 4)
        delta = p[:, :, :1] - p[:, :, 1:]
        joint = delta[:, 3]
        additive = delta[:, :3].sum(1)
        error = joint - additive
        np.testing.assert_allclose(error[~active], 0)
        for name, mask in [("all", active), ("near", active & near), ("far", active & ~near)]:
            magnitude = np.abs(error[mask])
            rows.append(
                dict(
                    split=split,
                    group=name,
                    pairs=mask.sum(),
                    joint=np.abs(joint[mask]).mean(),
                    mean_abs_error=magnitude.mean(),
                    p95_abs_error=np.quantile(magnitude, 0.95),
                    opposite_sign=(joint[mask] * additive[mask] < 0).mean(),
                )
            )
    table = pd.DataFrame(rows)
    assert np.isfinite(table.select_dtypes("number")).all().all()
    print(table.to_string(index=False))
    table.to_csv(OUT / "interaction.csv", index=False)


if __name__ == "__main__":
    main()
