"""Verify the matched control and compare fixed round-win mixtures by series."""

import numpy as np
import pandas as pd
from checkroles15 import contrasts
from earlywin15 import STEPS as EARLY
from swing15 import DEST, load_forecasts
from value15 import MODES, SEEDS, STEPS


def main():
    d, _, m = load_forecasts()
    base = m["candidate"]["win"][:, 1].astype(float)
    grid = pd.read_csv(DEST / "value.csv").set_index(["recipe", "epoch", "share"])
    assert grid.index.is_unique and len(grid) == len(MODES) * len(STEPS) * 2
    old = np.load(DEST / "earlywin-17-all.npy")[:, [EARLY.index(e) for e in STEPS]]
    models = {"pool18": base}
    for key in MODES:
        a = np.load(DEST / f"value-{key}.npy")
        assert a.shape == (len(SEEDS), len(STEPS), len(d)) and np.all((a >= 0) & (a <= 1))
        if key == "observed":
            print("Max control difference", np.abs(a - old).max())
            np.testing.assert_allclose(a, old, atol=1e-6, rtol=0)
        models[key] = 0.75 * base + 0.25 * a[:, STEPS.index(5)].mean(0)
    result = pd.concat(
        [contrasts(d, d.win.to_numpy(), models, c).assign(control=c) for c in ("pool18", "observed", "self")],
        ignore_index=True,
    )
    for key in MODES:
        np.testing.assert_allclose(
            result.loc[result.recipe == key, "brier"], grid.loc[(key, 5, 0.25), "brier"], atol=1e-10, rtol=0
        )
    result.to_csv(DEST / "value_paired.csv", index=False)
    print(
        result.iloc[: len(models)][["recipe", "brier", "gain", "lower", "upper", "improved", "gain_outside"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
