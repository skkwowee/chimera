"""Compare predictions at fixed weights for ten-active and non-Nuke subsets."""

import numpy as np
import pandas as pd
from compare15 import data, evaluate
from history15 import blend
from opening15 import EPOCHS, MODES, WEIGHTS
from swing15 import DEST, weights


def main():
    from features14 import ROOT

    frame, y, base, valid = data()
    use = (np.load(ROOT / "history.npy", mmap_mode="r")[valid, -1, :, 5] > 0).all(1)
    outside = use & ~frame["map"].str.lower().str.contains("nuke").to_numpy()
    assert 0 < outside.sum() < use.sum() == 4734
    grid = pd.read_csv(DEST / "opening.csv").set_index(["recipe", "epoch"])
    assert (
        len(grid) == len(MODES) * len(WEIGHTS) * len(EPOCHS)
        and grid.index.is_unique
        and np.isfinite(grid.to_numpy()).all()
    )
    ref = blend("rep-17-1-1", valid, base)
    models = {"general": ref}
    for mode in MODES:
        for method in WEIGHTS:
            key = f"opening-{mode}-{method}"
            models[key] = blend(key, valid, base)
            np.testing.assert_allclose(ref[~use], models[key][~use])
    result = evaluate(frame, y, ref, models).set_index("recipe")
    for mask, col in [(use, "ten_brier"), (outside, "ten_other_maps"), (use & ~outside, "ten_nuke")]:
        w = weights(frame)[mask]
        result[col] = [np.average((p[mask] - y[mask]) ** 2, weights=w) for p in models.values()]
    for key in list(models)[1:]:
        for col in ["ten_brier", "brier", "ap"]:
            np.testing.assert_allclose(result.loc[key, col], grid.loc[(key, 12), col])
    result.to_csv(DEST / "opening_paired.csv")
    print(result[["ten_brier", "ten_other_maps", "ten_nuke", "gain", "improved"]].round(6))


if __name__ == "__main__":
    main()
