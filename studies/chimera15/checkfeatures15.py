"""Match single-frame transfer ablations against the same three unmodified seeds."""

import numpy as np
import pandas as pd
from compare15 import data, evaluate
from swing15 import DEST, weights


def compare(prefix="mapfeatures"):
    frame, y, _, valid = data()
    grid = pd.read_csv(DEST / f"{prefix}.csv").set_index("recipe")
    assert grid.index.is_unique and np.isfinite(grid.to_numpy()).all()

    def load(key):
        a = np.load(DEST / f"{key}.npy")
        assert a.shape == (3, len(valid)) and np.all((a >= 0) & (a <= 1))
        return a[:, valid]

    ref = load("mapshort-shortxyz")
    models = {key: load("transfer-full" if key == "full" else f"{prefix}-{key}") for key in grid.index}
    avg = {key: a.mean(0) for key, a in models.items()}
    check = evaluate(frame, y, avg["full"], avg).set_index("recipe")
    np.testing.assert_allclose(check[grid.columns], grid, atol=1e-12)
    del avg["full"]
    table = evaluate(frame, y, ref.mean(0), {"control": ref.mean(0), **avg})
    w = weights(frame)
    entries = []
    for name in ["all", "excluding_nuke", *sorted(frame["map"].unique())]:
        use = frame["map"].eq(name).to_numpy()
        if name == "all":
            use = np.ones(len(y), bool)
        if name == "excluding_nuke":
            use = frame["map"].ne("nuke").to_numpy()
        wt = w[use] / w[use].sum()
        for key, p in avg.items():
            losses = ((models[key][:, use] - y[use]) ** 2 - (ref[:, use] - y[use]) ** 2) @ wt
            delta = wt @ ((p[use] - y[use]) ** 2 - (ref.mean(0)[use] - y[use]) ** 2)
            if name == "all":
                np.testing.assert_allclose(delta, -table.set_index("recipe").loc[key, "gain"], atol=1e-12)
            entries.append(
                dict(
                    recipe=key,
                    subset=name,
                    windows=use.sum(),
                    brier_increase=delta,
                    seed_min=losses.min(),
                    seed_max=losses.max(),
                    worse=(losses > 0).sum(),
                )
            )
    detail = pd.DataFrame(entries)
    table.to_csv(DEST / f"{prefix}_paired.csv", index=False)
    detail.to_csv(DEST / f"{prefix}_detail.csv", index=False)
    print(table[["recipe", "brier", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))
    print(detail.query("subset=='all' or subset=='excluding_nuke'").round(6).to_string(index=False))


if __name__ == "__main__":
    compare()
