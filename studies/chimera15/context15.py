"""Compare targeted training with the same-seed reference across observable subgroups."""

import numpy as np
import pandas as pd
from compare15 import data, evaluate
from focus15 import groups
from history15 import blend
from swing15 import DEST


def compare(prefix, expected):
    from features14 import development

    frame, y, base, valid = data()
    d, h, _, _ = development()
    pd.testing.assert_frame_equal(frame, d.loc[frame.index, frame.columns], check_dtype=False)
    reference = pd.read_csv(DEST / f"{prefix}.csv").set_index("recipe")
    assert (
        len(reference) == 1 + 12 * expected
        and reference.index.is_unique
        and np.isfinite(reference.drop(columns="precision").to_numpy()).all()
    )
    for key in reference.index[reference.precision.isna()]:
        from sequence15 import EPOCHS

        name, epoch, fraction = key.rsplit("-", 2)
        assert float(fraction) == 1 and reference.loc[key, "recall"] == 0
        raw = np.load(DEST / f"{name}.npy")[:, EPOCHS.index(int(epoch)), valid].mean(0)
        assert np.isfinite(raw).all() and raw.max() <= 0.5
    assert reference.precision.dropna().between(0, 1).all()
    control = blend("rep-17-1-1", valid, base)
    models = {"reference": control}
    for path in sorted(DEST.glob(f"{prefix}-17-1-1-*.npy")):
        models[path.stem] = blend(path.stem, valid, base)
    assert len(models) == expected + 1
    strata = groups(h[frame.index])
    results = []
    for group, idx in [("all", np.ones(len(frame), bool)), *strata.items()]:
        result = evaluate(frame[idx], y[idx], control[idx], {k: p[idx] for k, p in models.items()})
        if group == "all":
            for row in result.iloc[1:].itertuples():
                np.testing.assert_allclose(row.brier, reference.loc[row.recipe + "-12-0.5", "brier"])
        results.append(result.assign(group=group, windows=int(idx.sum())))
    table = pd.concat(results, ignore_index=True)
    table.to_csv(DEST / f"{prefix}_groups.csv", index=False)
    print(table[table.group == "all"][["recipe", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))
    print(
        table.sort_values("brier")
        .groupby("group")
        .head(1)[["group", "recipe", "gain", "recall", "precision"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    compare("focus", 8)
