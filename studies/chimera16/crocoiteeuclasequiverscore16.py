"""Paired Brier differences with round means and frozen-prediction series intervals."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverland16 import OUT, panel, store
from crocoiteeuclasequivernet16 import NAMES, SPLITS


def compare(rows, d, r, mask, lag, scope, split, values, tests, names):
    ids, rev, num = np.unique(r[mask], return_inverse=True, return_counts=True)
    series, group = np.unique(d.series.to_numpy()[ids], return_inverse=True)
    rng = np.random.default_rng(16573)
    weight = rng.multinomial(len(series), np.ones(len(series)) / len(series), size=2500)
    denom = weight @ np.bincount(group)

    def summarize(err):
        loss = err[mask] / num[rev, None]
        agg = np.zeros((len(series), loss.shape[1]))
        np.add.at(agg, group[rev], loss)
        return agg.sum(0) / len(ids), weight @ agg / denom[:, None]

    stats = {key: summarize(val) for key, val in values.items()}
    for one, two in tests:
        left, a = stats[one]
        right, b = stats[two]
        lo, hi = np.quantile(a - b, [0.025, 0.975], axis=0)
        for j, name in enumerate(names):
            rows.append(
                dict(
                    lag=lag,
                    scope=scope,
                    split=split,
                    design=one + "_vs_" + two,
                    endpoint=name,
                    n=len(ids),
                    series=len(series),
                    reads=mask.sum(),
                    one=left[j],
                    two=right[j],
                    difference=left[j] - right[j],
                    series_low=lo[j],
                    series_high=hi[j],
                )
            )


def main():
    b, z, d, q, base, keep, site, plant = panel()
    rows = []
    tests = [
        ("roster", "base"),
        ("range", "roster"),
        ("motion", "range"),
        ("vision", "motion"),
        ("lag", "vision"),
        ("swap", "vision"),
        ("cover", "vision"),
        ("other", "cover"),
        ("prior", "cover"),
        ("action", "team"),
        ("fake", "action"),
        ("turn", "cover"),
        ("cover", "roster"),
        ("action", "roster"),
        ("lean", "roster"),
    ]
    with np.load(store("land")) as a, np.load(store("net")) as net:
        for split in SPLITS:
            k = split + "_"
            vals = {key[len(k) :]: (net[key] - net["y"]) ** 2 for key in net if key.startswith(k)}
            for lag in (0, 16, 32):
                for scope, mask in [("all", a["lag"] == lag), ("first", (a["lag"] == lag) & a["first"])]:
                    compare(rows, d, a["r"], mask, lag, scope, split, vals, tests, NAMES)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequiverscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
