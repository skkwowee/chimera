"""Fixed map transfer comparisons with original development weights."""

import numpy as np
import pandas as pd
from compare15 import data, evaluate
from swing15 import DEST, weights


def main():
    frame, y, _, valid = data()
    grid = pd.read_csv(DEST / "mapaug.csv").set_index("recipe")
    assert grid.index.is_unique and len(grid) == 5 and np.isfinite(grid.to_numpy()).all()
    models = {}
    for key in [*grid.index, "short", "xyz"]:
        prefix = "transfer" if key in ("full", "short") else "mapcontext" if key == "xyz" else "mapaug"
        a = np.load(DEST / f"{prefix}-{key}.npy")
        assert a.shape == (3, len(valid)) and np.isfinite(a).all()
        models[key] = a.mean(0)[valid]
    aug = {k: v for k, v in models.items() if k in grid.index and k != "full"}
    models["aug_mean"] = np.mean(list(aug.values()), axis=0)
    models["short_xyz"] = (models["xyz"] + models["short"]) / 2
    rows = []
    for control in ["full", "xyz", "short"]:
        r = evaluate(frame, y, models[control], models).set_index("recipe")
        if control == "full":
            np.testing.assert_allclose(r.loc[grid.index, grid.columns], grid, atol=1e-12)
        rows.append(r.assign(control=control))
    paired = pd.concat(rows)
    paired.to_csv(DEST / "mapaug_paired.csv")
    w = weights(frame)
    stats = []
    for name in [*sorted(frame["map"].unique()), "excluding_nuke", "all"]:
        mask = frame["map"].eq(name).to_numpy()
        if name == "excluding_nuke":
            mask = ~frame["map"].eq("nuke").to_numpy()
        if name == "all":
            mask = np.ones(len(y), bool)
        stats.append(
            dict(
                subset=name,
                windows=mask.sum(),
                mass=w[mask].sum(),
                **{k: np.average((p[mask] - y[mask]) ** 2, weights=w[mask]) for k, p in models.items()},
            )
        )
    result = pd.DataFrame(stats)
    np.testing.assert_allclose(result.mass.iloc[:-2].sum(), 1)
    result.to_csv(DEST / "mapaug_detail.csv", index=False)
    print(result.round(6).to_string(index=False))
    print(rows[1][["gain", "lower", "upper", "improved"]].round(6))


if __name__ == "__main__":
    main()
