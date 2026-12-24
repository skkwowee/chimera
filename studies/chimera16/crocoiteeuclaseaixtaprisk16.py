"""Does access predict a first defuse attempt within three or eight seconds of the read?"""

from functools import partial

import numpy as np
import pandas as pd
from crocoiteeuclaseaixroutewin16 import routes
from crocoiteeuclaseaixsitewin16 import OUT, data, objective, store, test


def attempt(horizon, a, i, r):
    with np.load(OUT / "fuseclock-local.npz") as z:
        idx = np.searchsorted(z["r"], r)
        np.testing.assert_array_equal(z["r"][idx], r)
        now = a["now"][i]
        np.testing.assert_array_equal(z["tick"][idx] + now, a["tick"][i])
        np.testing.assert_allclose(z["bomb"][idx], a["bomb"][i])
        wait = z["wait"][idx]
        end = z["end"][idx]
        assert (now < end).all() and ((wait == -1) | ((wait > now) & (wait <= end))).all()
        y = (wait > now) & (wait <= np.minimum(now + horizon, end))
        print("reads, taps, earlier end without tap", len(i), y.sum(), ((end < now + horizon) & ~y).sum())
        return "tap" + str(horizon), y.astype(float)


def features(meta, a, i, pose, alive, base):
    designs, pairs = routes(meta, a, i, pose, alive, base)
    extra = objective(a, i, pose, alive, base)
    np.testing.assert_allclose(designs["distance"], extra["distance"])
    designs.update(coverage=extra["coverage"], wrong=extra["shuffle"], fake=extra["fake_distance"])
    pairs.extend(
        [
            ("distance", "tuned"),
            ("distance", "fake"),
            ("coverage", "distance"),
            ("coverage", "wrong"),
            ("ctline", "distance"),
        ]
    )
    return designs, pairs


if __name__ == "__main__":
    b, d, src, n, _ = data()
    rows, stats = [], []
    with np.load(store("land")) as a:
        for horizon in (192, 512):
            part, info = [], []
            for lag in (0, 16):
                test(
                    a,
                    b,
                    d,
                    src,
                    n,
                    lag,
                    part,
                    info,
                    custom=features,
                    outcome=partial(attempt, horizon),
                    smoothing=0.002,
                )
            rows.extend(dict(ticks=horizon, **row) for row in part)
            stats.extend(dict(ticks=horizon, **row) for row in info)
    for name, values in [("taprisk", rows), ("tapriskstats", stats)]:
        pd.DataFrame(values).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")
