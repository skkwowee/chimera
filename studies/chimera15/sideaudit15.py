"""Recheck all side-pooling contrasts using synchronized sign changes by series."""

import numpy as np
import pandas as pd
from revision15 import windows
from sidepool15 import MODES
from swing15 import DEST, load_forecasts, weights


def flips(contributions):
    # A shared sign preserves the dependence between comparisons within a series.
    assert contributions.shape[0] == 16
    norm = np.linalg.norm(contributions, axis=0)
    assert (norm > 0).all()
    unit = contributions / norm
    signs = 1.0 - 2 * ((np.arange(2**16)[:, None] >> np.arange(16)) & 1)
    stats = abs(signs @ unit)
    np.testing.assert_allclose(stats[0], abs(contributions.sum(0)) / norm, atol=1e-10)
    np.testing.assert_allclose(stats[0], stats[-1])
    cut = stats[0] - 1e-10
    raw = (stats >= cut).mean(0)
    family = (stats.max(1, keepdims=True) >= cut).mean(0)
    assert (family >= raw).all()
    return raw, family


def main():
    from features14 import development

    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    mask = windows(dev, h)[1]["quiet"]
    quiet = dev[mask].sort_values("seconds")
    keys = ["series", "demo", "round"]
    cohorts = dict(
        all=dev,
        window=dev[mask],
        first=quiet.drop_duplicates(keys),
        after45=quiet[quiet.seconds >= 45].drop_duplicates(keys),
    )
    table = pd.read_csv(DEST / "sidepool.csv")
    assert len(table) == 72 and not table.duplicated(["split", "sample", "control", "recipe"]).any()
    series = np.sort(dev.series.unique())
    cols = []
    for row in table.itertuples():
        suffix = "maps" if row.split == "maps" else ""
        frame = cohorts[row.sample]
        assert len(frame) == row.windows
        ix = dev.index.get_indexer(frame.index)
        w = weights(frame) if row.sample != "window" else np.full(len(frame), 1 / len(frame))
        baseline = np.load(DEST / f"widepool{suffix}-{row.control}.npy")[:, ix]
        assert row.recipe in MODES
        test = np.load(DEST / f"sidepool{suffix}-{row.recipe}.npy")[:, ix]
        truth = frame.win.to_numpy()
        old = (baseline.mean(0) - truth) ** 2
        new = (test.mean(0) - truth) ** 2
        np.testing.assert_allclose([w @ old, w @ new], [row.reference, row.brier], atol=1e-10)
        grouped = pd.Series(w * (old - new), index=frame.series).groupby(level=0).sum().reindex(series)
        assert np.isfinite(grouped).all()
        np.testing.assert_allclose(grouped.sum(), row.gain, atol=1e-10)
        cols.append(grouped.to_numpy())
    table["single_tail_fraction"], table["maximum_tail_fraction"] = flips(np.column_stack(cols))
    table.to_csv(DEST / "sideaudit.csv", index=False)
    print(table.nsmallest(5, "single_tail_fraction").round(6).to_string(index=False))
    print(
        table[(table.split == "maps") & (table["sample"] == "after45") & (table.control == "unweighted")]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
