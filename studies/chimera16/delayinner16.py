"""Inner series predictions for winner training. Outer test labels never enter fits."""

import numpy as np
import pandas as pd
from delayrisk16 import data, fit, signature
from history16 import OUT, development, folds, load_forecasts


def main(repaired=False):
    tag = "prior" if repaired else ""
    d, h, _, _ = development()
    r, j, y, x = data(d, h, repaired)
    n = len(load_forecasts()[0])
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"] > 0)
    sig = signature(x)
    for split in ("teams", "maps"):
        with np.load(OUT / f"delayrisk{tag}-{split}-local.npz") as cache:
            if repaired:
                assert cache["signature"].item() == sig
            np.testing.assert_array_equal(cache["r"], r[r < n])
            np.testing.assert_array_equal(cache["j"], j[r < n])
        for num, (_, _, tr, te) in enumerate(folds(d, split == "maps")):
            a = np.flatnonzero(np.isin(r, tr))
            b = np.flatnonzero(np.isin(r, te))
            if not len(b):
                assert not np.isin(ix, te).any()
                continue
            groups = pd.factorize(d.series.iloc[r[a]], sort=True)[0] % 3
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            preds = {key: np.full((len(a), 2), np.nan) for key in ("long", "move")}
            for k in range(3):
                train = a[groups != k]
                test = a[groups == k]
                assert not set(d.series.iloc[r[train]]) & set(d.series.iloc[r[test]])
                for key, p in preds.items():
                    p[groups == k] = fit(x[key], y, train, test)[:, 1:]
            assert all(np.isfinite(p).all() for p in preds.values())
            np.savez(OUT / f"delayinner{tag}-{split}-{num}-local.npz", a=a, b=b, r=r[a], j=j[a], signature=sig, **preds)
            print(split, num, len(a), len(b), flush=True)


if __name__ == "__main__":
    main()
