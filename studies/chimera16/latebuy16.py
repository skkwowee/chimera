"""Opening equipment at first late preplant forecast in each development round.

Select before stratifying on alive balance. Recompute equal series weights
within each subset and give each round within series one vote. Positive gap
means underprediction of T wins. Evaluate the same shift even for CT gear
advantages as a countercheck. Percentile intervals resample series only.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import weights
from weightbuy16 import gear


def main():
    d = load_forecasts()[0]
    n = len(d)
    x = development()[1][:n, -1]
    f = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[:n, 0]
    adv = gear(f[:, :, 0], f[:, :, 2])[0]
    _, even = gear(x[:, :, 5], x[:, :, 7])
    keys = ["series", "demo", "round"]
    first = d[(d.seconds >= 60) & (x[:, 0, 13] == 0)].sort_values("seconds").drop_duplicates(keys)
    assert not first.duplicated(keys).any()
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        old = np.load(OUT / f"clockweights-{split}-local.npz")["window"][1]
        timed = np.load(OUT / f"weightmix-{split}-local.npz")["series"]
        p = np.clip(ref + 0.5 * (timed - old), 0, 1)
        for side, mask in [("T", adv >= 1000), ("CT", adv <= -1000), ("close", abs(adv) < 1000)]:
            for state, group in [("all", np.ones(n, bool)), ("even", even), ("uneven", ~even)]:
                z = first[(mask & group)[first.index]]
                idx = z.index.to_numpy()
                w = weights(z)
                y = z.win.to_numpy()
                a, b = ref[idx], p[idx]
                delta = (a - y) ** 2 - (b - y) ** 2
                stats = np.column_stack([y, a, b, y - a, y - b, delta])
                series = pd.DataFrame(stats).groupby(z.series.to_numpy()).mean().to_numpy()
                np.testing.assert_allclose(w @ stats, series.mean(0), atol=1e-12)
                draw = np.random.default_rng(16).integers(0, len(series), (5000, len(series)))
                lo, hi = np.quantile(series[draw, 4].mean(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        opening=side,
                        alive=state,
                        rounds=len(z),
                        series=len(series),
                        raw_t_wins=y.sum(),
                        first_min=z.seconds.min(),
                        first_max=z.seconds.max(),
                        t_win=w @ y,
                        clock=w @ a,
                        shifted=w @ b,
                        clock_gap=w @ (y - a),
                        shifted_gap=w @ (y - b),
                        gap_low=lo,
                        gap_high=hi,
                        under_series=(series[:, 4] > 0).sum(),
                        brier_gain=w @ delta,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "latebuy.csv", index=False)


if __name__ == "__main__":
    main()
