"""Retrospective calibration of no-plant round ends in the next 20 seconds.
Duration and eligible-window counts use future information for auditing only.
All stratum weights preserve their share of each full evaluation population.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, load_forecasts
from order16 import weights


def main():
    d = load_forecasts()[0]
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"][: len(d)] > 0)
    dev = d.iloc[ix].reset_index(drop=True)
    stop = round_limits(dev)
    delay = np.load(OUT / "plantregion-local.npz")["delay"][ix]
    y = (stop <= 1280) & (delay > 20)
    assert len(ix) == 5831 and y.sum() == 747
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    count = np.bincount(rd)[rd]
    duration = stop / 64 + dev.seconds.to_numpy()
    assert pd.Series(duration).groupby(rd).nunique().max() == 1
    regimes = dict(window=np.ones(len(ix)) / len(ix), round=1 / (count * len(np.unique(rd))), default=weights(dev))
    rows = []
    for split in ("maps", "teams"):
        p = np.load(OUT / f"plantcompete-{split}-local.npz")["team"][:, 2]
        assert len(p) == len(ix) and np.isfinite(p).all()
        for name, w in regimes.items():
            np.testing.assert_allclose(w.sum(), 1)
            for factor, values, bounds in [
                ("all", duration, []),
                ("duration_s", duration, [40, 60, 80, 100]),
                ("eligible_windows", count, [4, 8, 12, 16]),
                ("forecast", p, [0.05, 0.1, 0.2, 0.4, 0.6]),
            ]:
                cuts = np.digitize(values, bounds, right=True)
                subtotal = 0
                for k, b in enumerate([*bounds, np.inf]):
                    a = cuts == k
                    if not a.any():
                        continue
                    mass = w[a].sum()
                    v = w[a] / mass
                    gap = v @ (y[a] - p[a])
                    subtotal += mass * gap
                    rows.append(
                        dict(
                            split=split,
                            weight=name,
                            factor=factor,
                            upper_inclusive=b,
                            windows=a.sum(),
                            rounds=len(np.unique(rd[a])),
                            events=y[a].sum(),
                            mass=mass,
                            observed=v @ y[a],
                            forecast=v @ p[a],
                            underestimate=gap,
                            contribution=mass * gap,
                            brier=v @ ((y[a] - p[a]) ** 2),
                        )
                    )
                np.testing.assert_allclose(subtotal, w @ (y - p))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "plantbias.csv", index=False)
    print(
        out.query("split=='maps' and (factor=='all' or (weight=='default' and factor!='forecast'))")
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
