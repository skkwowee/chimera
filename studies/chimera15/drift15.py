"""Match simple movement forecasts to the trajectory diagnostic in paths15."""

import numpy as np
import pandas as pd
from paths15 import build
from swing15 import DEST, partition


def main():
    from features14 import development

    d, h, r, _ = development()
    _, path, present, _ = build(d, h, r)
    step = (h[:, -1, :, :3] - h[:, -2, :, :3]) / 300
    records = []
    for fold in range(8):
        _, te = partition(d, fold)
        mask = present[te]
        n = mask.sum((1, 2))
        for rate in (0, 0.25, 0.5, 0.75, 0.9, 1):
            # Fraction of the preceding half-second displacement retained at each step.
            mult = (rate ** np.arange(1, 11, dtype=float)).cumsum()
            pred = (step[te, None] * mult[None, :, None, None]).clip(-4, 4)
            err = (np.linalg.norm(pred - path[te], axis=-1) * mask).sum((1, 2))
            records.append(
                dict(fold=fold, retention=rate, scenes=(n > 0).sum(), mean_error=(err[n > 0] / n[n > 0]).mean())
            )
    df = pd.DataFrame(records)
    ref = pd.read_csv(DEST / "paths_trajectory.csv").groupby("fold").first()
    zero = df[df.retention == 0]
    np.testing.assert_allclose(ref.persistence, zero.mean_error, atol=1e-6)
    np.testing.assert_array_equal(ref.scenes, zero.scenes)
    print(df.groupby("retention").mean_error.mean())
    df.to_csv(DEST / "drift.csv", index=False)


if __name__ == "__main__":
    main()
