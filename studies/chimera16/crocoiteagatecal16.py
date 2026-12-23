"""Series-equal sensitivity, accuracy and calibration for streamed win probabilities."""

import numpy as np
import pandas as pd
from crocoiteagatestream16 import FILE, ROUTE, development, sample
from crocoitebondscore16 import OUT


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(ROUTE) as f:
        np.testing.assert_array_equal(a["s"], f["s"])
        r = z["r"][a["s"]]
        y = f["y"][:, 4]
        for name, mask in (("all", r >= 0), ("first", f["first"]), ("close", abs(a["strict_base"] - 0.5) < 0.15)):
            ids, q = np.unique(r[mask], return_inverse=True)
            series = pd.factorize(d.iloc[ids].series)[0]
            n = series.max() + 1
            weight = 1 / np.bincount(q)[q] / len(ids)
            rng = np.random.default_rng(161)
            draws = rng.integers(n, size=(5000, n))
            for split in ("strict", "teams", "maps"):
                if name == "close" and split != "strict":
                    continue
                key = split + "_"
                for mode in ("base", "blend", "strong", "feed", "online", "high", "remain", "fight", "excess"):
                    pred = a[key + mode][mask]
                    prior = a[key + ("feed" if mode in ("feed", "online", "high") else "base")][mask]
                    truth = y[mask]
                    delta = (pred - truth) ** 2 - (prior - truth) ** 2
                    changes = np.bincount(series[q], weights=delta * weight) / np.bincount(series[q], weights=weight)
                    lo, hi = np.quantile(changes[draws].mean(1), [0.025, 0.975])
                    error = (pred > 0.5) != truth
                    orig = (prior > 0.5) != truth
                    ece = np.abs(np.bincount((pred * 10).astype(int).clip(0, 9), weights=(truth - pred) * weight)).sum()
                    rows.append(
                        dict(
                            split=split,
                            scope=name,
                            mode=mode,
                            rounds=len(ids),
                            series=n,
                            better=(changes < 0).sum(),
                            worse=(changes > 0).sum(),
                            equal_series=changes.mean(),
                            low=lo,
                            high=hi,
                            median=np.median(changes),
                            brier=weight @ (pred - truth) ** 2,
                            accuracy=weight @ (~error),
                            fixed=weight @ (orig & ~error),
                            broken=weight @ (~orig & error),
                            ece=ece,
                            mean=weight @ pred,
                            observed=weight @ truth,
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteagatecal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
