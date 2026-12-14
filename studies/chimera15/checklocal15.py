"""Test the map-exclusion mixtures on the original team-excluded development forecasts."""

import numpy as np
import pandas as pd
from compare15 import data, evaluate
from sequence15 import EPOCHS
from swing15 import DEST, weights


def main():
    frame, y, base, valid = data()
    table = pd.read_csv(DEST / "local.csv").set_index("recipe")
    assert len(table) == 49 and table.index.is_unique
    w = weights(frame)
    models = {}
    for frames in [1, 17]:
        ordinary = np.concatenate([np.load(DEST / f"{key}-{frames}-1-1.npy") for key in ["seq", "rep"]])
        assert ordinary.shape == (6, len(EPOCHS), len(valid))
        models[f"ordinary{frames}"] = ordinary[:, EPOCHS.index(12), valid].mean(0)
        for kind in ["xyz", "relative"]:
            key = f"local-{frames}-1-1-{kind}"
            pred = np.load(DEST / f"{key}.npy")
            assert pred.shape == ordinary.shape and np.isfinite(pred).all()
            q = pred[:, EPOCHS.index(12), valid].mean(0)
            np.testing.assert_allclose(w @ ((q - y) ** 2), table.loc[key + "-12-1", "brier"])
            models[f"{kind}{frames}"] = q
    models["local_mix"] = (models["relative1"] + models["xyz17"]) / 2
    models["standard_mix"] = (models["ordinary1"] + models["ordinary17"]) / 2
    models["combined"] = (models["local_mix"] + models["standard_mix"]) / 2
    rows = []
    for share in (1, 0.5):
        p = {k: share * v + (1 - share) * base for k, v in models.items()}
        for control, variants in [
            ("standard_mix", ["local_mix", "combined"]),
            ("ordinary17", ["xyz17", "relative17", "local_mix", "combined"]),
            ("ordinary1", ["xyz1", "relative1"]),
        ]:
            rows.append(
                evaluate(frame, y, p[control], {v: p[v] for v in variants}).assign(control=control, share=share)
            )
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(DEST / "local_matched.csv", index=False)
    print(
        result[["share", "control", "recipe", "brier", "gain", "lower", "upper", "improved"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
