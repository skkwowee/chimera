"""Compare history ablations and examine failure modes in the full blend."""

import numpy as np
import pandas as pd
from compare15 import data, evaluate
from history15 import blend
from swing15 import DEST, score


def main():
    from features14 import development

    frame, y, base, valid = data()
    full = blend("rep-17-1-1", valid, base)
    reference = pd.read_csv(DEST / "ablate.csv").set_index("recipe")
    assert len(reference) == 97 and reference.index.is_unique and np.isfinite(reference.to_numpy()).all()
    models = {path.stem: blend(path.stem, valid, base) for path in DEST.glob("drop-17-1-1-*.npy")}
    assert len(models) == 8
    comparisons = evaluate(frame, y, full, models).sort_values("gain", ascending=False)
    for row in comparisons.itertuples():
        np.testing.assert_allclose(row.brier, reference.loc[row.recipe + "-12-0.5", "brier"])
    comparisons.to_csv(DEST / "removal.csv", index=False)
    print(comparisons[["recipe", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))
    d, h, _, _ = development()
    pd.testing.assert_frame_equal(frame, d.loc[frame.index, frame.columns], check_dtype=False)
    x = h[frame.index, -1]
    alive = x[:, :, 5] > 0
    count = alive.sum(1)
    walking = ((x[:, :, 10] > 0) & alive).sum(1)
    groups = {
        "clock": np.digitize(frame.seconds, [30, 60, 90]),
        "map": frame["map"].to_numpy(),
        "alive": np.digitize(count, [5, 8, 10]),
        "walking": np.minimum(walking, 3),
    }
    rows = []
    for axis, values in groups.items():
        assert len(values) == len(y)
        for value in np.unique(values):
            sel = values == value
            subset = frame[sel]
            a, b = [score(subset, y[sel], p[sel]) for p in [base, full]]
            rows.append(
                dict(
                    axis=axis,
                    group=value,
                    windows=int(sel.sum()),
                    series=subset.series.nunique(),
                    control=a["brier"],
                    gain=a["brier"] - b["brier"],
                    control_recall=a["recall"],
                    **b,
                )
            )
    result = pd.DataFrame(rows)
    assert result.groupby("axis").windows.sum().eq(len(y)).all()
    result.to_csv(DEST / "slices.csv", index=False)
    print(
        result[["axis", "group", "windows", "series", "gain", "precision", "recall", "prevalence"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
