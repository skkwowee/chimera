"""Historical torso-ray backtest with no future frames supplied to projection.

At -0.5 s project positions using the previous half-second of motion.
Compare the projected ray with the archived ray at 0. The 0.25 s
projection is a shorter displacement sensitivity, evaluated at 0 too.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from projectray16 import project


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    past = h[:n, :-1]
    p = project(d.iloc[:n], past)
    assert p.shape == (n, 10, 10, 2, 2) and p.dtype == bool
    rays = np.load(OUT / "sight-local.npy", mmap_mode="r")[:n, ..., 0]
    side = np.arange(10) // 5
    live = (h[:n, -3:, :, 5] > 0).all(1)
    use = live[:, :, None] & live[:, None, :] & (side[:, None] != side) & ~rays[:, 0]
    row, a, b = np.where(use)
    actual = rays[row, 1, a, b]
    maps = dev["map"].to_numpy()[row]
    rows = []
    for label, mask in [("all", np.ones(len(row), bool)), *((m, maps == m) for m in np.unique(maps))]:
        y = actual[mask]
        for step, seconds in enumerate((0.25, 0.5)):
            fwd, rev = p[row[mask], a[mask], b[mask], :, step].T
            for name, q in (
                ("forward", fwd),
                ("mirror", rev),
                ("forward_only", fwd & ~rev),
                ("mirror_only", rev & ~fwd),
            ):
                tp = (q & y).sum()
                fp = (q & ~y).sum()
                fn = (~q & y).sum()
                tn = (~q & ~y).sum()
                assert tp + fp + fn + tn == len(y)
                rows.append(
                    dict(
                        map=label,
                        seconds=seconds,
                        mode=name,
                        pairs=len(y),
                        windows=np.unique(row[mask]).size,
                        actual=y.sum(),
                        predicted=q.sum(),
                        tp=tp,
                        fp=fp,
                        fn=fn,
                        tn=tn,
                        precision=tp / q.sum() if q.any() else np.nan,
                        recall=tp / y.sum() if y.any() else np.nan,
                        error=(fp + fn) / len(y),
                        hold_error=y.mean(),
                    )
                )
    t = pd.DataFrame(rows)
    print(t[t["map"] == "all"].round(5).to_string(index=False))
    t.to_csv(Path(__file__).parent / "development" / "projectionbins.csv", index=False)


if __name__ == "__main__":
    main()
