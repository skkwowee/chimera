"""Paired series bootstrap of binned calibration error. Resample whole
series with equal weight per round. Intervals conditional on refitted predictions."""

import numpy as np
import pandas as pd
from crocoiteazuritecal16 import FILE, ROUTE, STREAM, development, sample
from crocoitebondscore16 import OUT


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(STREAM) as b, np.load(ROUTE) as f:
        s = f["s"]
        for obj in (a, b):
            np.testing.assert_array_equal(obj["s"], s)
        y = f["y"][:, 4]
        r = z["r"][s]
        for scope, mask in (("all", s >= 0), ("first", f["first"])):
            ids, q = np.unique(r[mask], return_inverse=True)
            w = 1 / np.bincount(q)[q]
            j = pd.factorize(d.iloc[ids].series)[0][q]
            n = j.max() + 1
            sample_w = np.random.default_rng(705).multinomial(n, np.full(n, 1 / n), size=5000)
            den = sample_w @ np.bincount(j, weights=w)
            for split in ("strict", "teams", "maps"):
                key = split + "_"
                probs = dict(
                    original=b[key + "feed"],
                    fixed=b[key + "online"],
                    fit=a[key + "pathfit"],
                    scale=a[key + "pathscale"],
                    high=b[key + "high"],
                )
                for k in (5, 10, 20):
                    bank = {}
                    for mode, p in probs.items():
                        delta = np.zeros((n, k))
                        np.add.at(delta, (j, (p[mask] * k).astype(int).clip(0, k - 1)), (p[mask] - y[mask]) * w)
                        bank[mode] = (abs(delta.sum(0)).sum() / len(ids), abs(sample_w @ delta).sum(1) / den)
                    for mode in ("fit", "scale", "high"):
                        for name in ("fixed", "original"):
                            v, draw = bank[mode]
                            ref, old = bank[name]
                            lo, hi = np.quantile(draw - old, [0.025, 0.975])
                            rows.append(
                                dict(
                                    scope=scope,
                                    split=split,
                                    bins=k,
                                    design=mode,
                                    reference=name,
                                    ece=v,
                                    baseline=ref,
                                    delta=v - ref,
                                    low=lo,
                                    high=hi,
                                )
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteazuritereliability.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
