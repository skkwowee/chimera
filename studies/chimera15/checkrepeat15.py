"""Compare history and location under team and map exclusions across seed blocks."""

from itertools import combinations

import numpy as np
import pandas as pd
from compare15 import data, evaluate
from swing15 import DEST, weights


def main():
    d, y, _, valid = data()
    grid = pd.read_csv(DEST / "maprepeat.csv").set_index("recipe")
    assert set(grid.index) == {"short", "xyz", "full", "shortxyz"} and grid.index.is_unique
    rows = []
    losses = []
    blocks = []
    w = weights(d)
    other = d["map"].ne("nuke").to_numpy()
    for block in ["original", "repeat"]:
        models = {}
        for key in grid.index:
            if block == "original" and key == "shortxyz":
                continue
            prefix = "maprepeat" if block == "repeat" else "mapcontext" if key == "xyz" else "transfer"
            a = np.load(DEST / f"{prefix}-{key}.npy")
            assert a.shape == (3, len(valid)) and np.all((a >= 0) & (a <= 1))
            models[key] = a[:, valid]
        blocks.append(models)
        models["mix"] = (models["short"] + models["xyz"]) / 2
        if "shortxyz" in models:
            models["masked_mix"] = (models["shortxyz"] + models["xyz"]) / 2
        for i in range(3):
            losses.append(
                dict(
                    block=block,
                    seed=([315, 415, 515] if block == "original" else [2215, 2315, 2415])[i],
                    **{k: w @ (p[i] - y) ** 2 for k, p in models.items()},
                )
            )
        avg = {k: p.mean(0) for k, p in models.items()}
        for control in ["full", "short", "xyz"]:
            result = evaluate(d, y, avg[control], avg).set_index("recipe")
            if block == "repeat" and control == "full":
                np.testing.assert_allclose(result.loc[grid.index, grid.columns], grid, atol=1e-12)
            result["excluding_nuke"] = [np.average((p[other] - y[other]) ** 2, weights=w[other]) for p in avg.values()]
            rows.append(result.assign(block=block, control=control))
    pooled = {key: np.vstack([block[key] for block in blocks]) for key in ("short", "xyz", "full")}
    mixed = []
    for idx in combinations(range(6), 3):
        use = np.isin(np.arange(6), idx)
        mixed.append(np.where(use[:, None], pooled["short"], pooled["xyz"]).mean(0))
    assert len(mixed) == 20
    summary = []
    for subset, mask in [("all", np.ones(len(y), bool)), ("excluding_nuke", other)]:

        def loss(a, mask=mask):
            return np.average((a[mask] - y[mask]) ** 2, weights=w[mask])

        values = np.array([loss(p) for p in mixed])
        for key, a in pooled.items():
            score = loss(a.mean(0))
            summary.append(
                dict(
                    subset=subset,
                    control=key,
                    brier=score,
                    mixed_mean=values.mean(),
                    mixed_min=values.min(),
                    mixed_max=values.max(),
                    improved=(values < score).sum(),
                )
            )
    matched = pd.DataFrame(summary)
    matched.to_csv(DEST / "maprepeat_equal.csv", index=False)
    print(matched.round(7).to_string(index=False))
    table = pd.concat(rows).reset_index()
    table.to_csv(DEST / "maprepeat_paired.csv", index=False)
    detail = pd.DataFrame(losses).melt(id_vars=["block", "seed"], var_name="recipe", value_name="brier").dropna()
    assert len(detail) == 30
    detail.to_csv(DEST / "maprepeat_seeds.csv", index=False)
    print(
        table.query("control=='full' or recipe=='mix'")[
            ["block", "recipe", "control", "brier", "gain", "lower", "upper", "improved", "excluding_nuke"]
        ]
        .round(6)
        .to_string(index=False)
    )
    print(pd.DataFrame(losses).round(6))


if __name__ == "__main__":
    main()
