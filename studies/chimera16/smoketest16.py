"""Forecast one-second directed damage on otherwise open smoke crossings."""

import numpy as np
import pandas as pd
from firstrike16 import angles
from history16 import OUT, development, folds, load_forecasts
from perception16 import channels
from sklearn.linear_model import LogisticRegression
from smokeage16 import ages


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    info = channels(h, True)
    count, age = ages(d, h[:, -1])
    np.testing.assert_array_equal(count > 0, info["smoke"][:, -1])
    np.savez(OUT / "smokeage-local.npz", count=count, age=age)
    side = np.arange(10) // 5
    r, a, b = np.where(
        (count == 1) & info["available"][:, -1] & (info["flash"][:, -1, :, None] <= 0) & (side[:, None] != side)
    )
    hit = np.load(OUT / "outcomes-local.npz")["damage"][r, a, b]
    y = (hit > 0) & (hit <= 64)
    dist, aim = angles(h[:, -1])
    spot = np.load(OUT / "spots-local.npy", mmap_mode="r")
    base = np.column_stack(
        [
            np.exp(-dist[r, a, b] / 800),
            aim[r, a, b],
            aim[r, b, a],
            h[r, -1, a, 7] / 5000,
            h[r, -1, b, 7] / 5000,
            h[r, -1, a, 13],
            d.seconds.to_numpy()[r] / 100,
            info["available"][r, 0, a, b],
            info["smoke"][r, 0, a, b],
        ]
    )
    t = age[r, a, b] / 64
    bins = np.column_stack([t < 1, t >= 18, t >= 20])
    rows = []
    for split in ("teams", "maps"):
        for spots in (False, True):
            x = base
            if spots:
                x = np.column_stack([x, spot[r, -1, a, b], spot[r, -1, b, a]])
            for mode in ("static", "age", "shuffle"):
                pred = np.full(len(r), np.nan)
                for _, _, tr, te in folds(d, split == "maps"):
                    train = np.isin(r, tr)
                    test = np.isin(r, te)
                    z = x
                    if mode != "static":
                        extra = bins.copy()
                        if mode == "shuffle":
                            extra[train] = np.random.default_rng(43).permutation(extra[train])
                        z = np.column_stack([x, extra])
                    model = LogisticRegression(C=1, max_iter=300).fit(z[train], y[train])
                    pred[test] = model.predict_proba(z[test])[:, 1]
                use = r < n
                assert np.isfinite(pred[use]).all()
                loss = (pred - y) ** 2
                if mode == "static":
                    ref = loss
                by = pd.Series((ref - loss)[use]).groupby(d.series.to_numpy()[r[use]]).mean()
                late = use & (t >= 18)
                rows.append(
                    dict(
                        split=split,
                        spot=spots,
                        mode=mode,
                        pairs=use.sum(),
                        brier=loss[use].mean(),
                        gain=(ref - loss)[use].mean(),
                        better=(by > 0).sum(),
                        late_expected=pred[late].mean(),
                        late_observed=y[late].mean(),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "smoketest.csv", index=False)


if __name__ == "__main__":
    main()
