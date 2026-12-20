"""Descriptive T-win residual associations with quiet-window fight scores.
Intensity sums pair risks (not a probability). Exposure is each player's
share of incident score. Signed concentration = T minus CT share-squared
sums. Positive implies more concentration on the T side. Excess subtracts
uniform-share floors. Signed load scales concentration by intensity.
Each round has unit weight within scope. Marginal slopes in T-win units per
observed predictor SD. Bootstrap resamples series, holding that SD fixed.
Repeated development outcomes, no refits or causal interpretation.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    rows = []
    for split in ["teams", "maps"]:
        z = np.load(OUT / f"gappool-{split}-local.npz")
        keys = np.load(OUT / f"gaptimely-{split}-local.npz")
        r, e, i, j = [keys[k] for k in ["r", "e", "i", "j"]]
        np.testing.assert_array_equal(keys["forward"], z["forward"])
        assert len(r) == 8854 and max(r) < len(d)
        f = d.iloc[r]
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        series = pd.factorize(f.series)[0]
        boot = np.random.default_rng(16).multinomial(16, np.ones(16) / 16, size=5000)
        alive = np.zeros((len(r), 10), bool)
        alive[e, i] = True
        alive[e, j] = True
        counts = alive.reshape(-1, 2, 5).sum(2)
        equal = counts[:, 0] == counts[:, 1]
        y = f.win.to_numpy()
        p = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"][r]
        residual = y - p
        signals = {}
        for name in ["forward", "total"]:
            score = z[name]
            assert (score > 0).all()
            load = np.zeros((len(r), 10))
            for slot in [i, j]:
                np.add.at(load, (e, slot), score)
            intensity = np.bincount(e, weights=score)
            share = load.reshape(-1, 2, 5) / intensity[:, None, None]
            np.testing.assert_allclose(share.sum(2), 1)
            hhi = (share**2).sum(2)
            signed = hhi[:, 0] - hhi[:, 1]
            excess = signed - 1 / counts[:, 0] + 1 / counts[:, 1]
            signals[name] = np.c_[intensity, signed, excess, intensity * signed]
        signals["difference"] = signals["total"] - signals["forward"]
        for scope, idx in dict(
            all=np.arange(len(r)), equal=np.flatnonzero(equal), first=choose(rd, f.seconds.to_numpy(), r >= 0)
        ).items():
            w = 1 / np.bincount(rd[idx])[rd[idx]]
            for name, block in signals.items():
                for label, x in zip(["intensity", "concentration", "excess", "load"], block[idx].T, strict=True):
                    mean = np.average(x, weights=w)
                    sd = np.sqrt(np.average((x - mean) ** 2, weights=w))
                    a = (x - mean) / sd
                    b = residual[idx]
                    stats = np.c_[np.ones_like(a), a, b, a * a, a * b] * w[:, None]
                    sums = np.zeros((16, 5))
                    np.add.at(sums, series[idx], stats)

                    def slope(v):
                        n, s, t, u, q = v.T
                        return (n * q - s * t) / (n * u - s * s)

                    low, high = np.quantile(slope(boot @ sums), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            model=name,
                            signal=label,
                            windows=len(idx),
                            rounds=np.unique(rd[idx]).size,
                            mean=mean,
                            sd=sd,
                            raw=np.average(a * y[idx], weights=w),
                            expected=np.average(a * p[idx], weights=w),
                            residual=slope(sums.sum(0)),
                            low=low,
                            high=high,
                            positive=(slope(sums) > 0).sum(),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapexposure.csv", index=False)
    print(out.query("scope=='all' or (model=='total' and signal!='excess')").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
