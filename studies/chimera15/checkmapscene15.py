"""Compare direct and scene change predictors within matched transfer protocols."""

import numpy as np
import pandas as pd
from checkroles15 import contrasts
from compare15 import data
from mapscene15 import MODES
from swing15 import DEST, weights


def main(repeat=False):
    study = "mapsceneagain" if repeat else "mapscene"
    frame, y, _, valid = data()
    grid = pd.read_csv(DEST / f"{study}.csv").set_index("recipe")
    assert list(grid.index) == list(MODES)
    results = []
    detail = []
    fixed = []
    w = weights(frame)
    for name in MODES:
        prefix = {"shortxyz": "mapshort", "xyz": "mapcontext"}.get(name, "transfer")
        if repeat:
            prefix = "maprepeat"
        direct = np.load(DEST / f"{prefix}-{name}.npy")
        arr = np.load(DEST / f"{study}-{name}.npy")
        assert arr.shape == (3, len(valid), 3) and direct.shape == (3, len(valid))
        np.testing.assert_allclose(arr.sum(-1), 1, atol=1e-5)
        scene = arr[:, :, [0, 2]].sum(2)[:, valid]
        direct = direct[:, valid]
        models = {"direct": direct.mean(0), "scene": scene.mean(0), "quarter": (0.75 * direct + 0.25 * scene).mean(0)}
        table = contrasts(frame, y, models, "direct")
        for n in (1, 2):
            for i in range(3):
                take = np.arange(3) == i if n == 1 else np.arange(3) != i
                equal = np.where(take[:, None], scene, direct).mean(0)
                scores = contrasts(frame, y, {"direct": models["direct"], "mix": equal}, "direct")
                fixed.append(scores.iloc[1:].assign(inputs=name, scene_count=n, allocation=i))
        np.testing.assert_allclose(table.set_index("recipe").loc["scene", grid.columns], grid.loc[name], atol=1e-12)
        results.append(table.assign(inputs=name))
        for k in sorted(frame["map"].unique()):
            take = frame["map"].eq(k).to_numpy()
            wt = w[take] / w[take].sum()
            detail.append(
                dict(
                    inputs=name,
                    map=k,
                    windows=take.sum(),
                    mass=w[take].sum(),
                    **{key: wt @ (p[take] - y[take]) ** 2 for key, p in models.items()},
                )
            )
    df = pd.concat(results, ignore_index=True)
    df.to_csv(DEST / f"{study}_paired.csv", index=False)
    sub = pd.DataFrame(detail)
    np.testing.assert_allclose(sub.groupby("inputs").mass.sum(), 1)
    sub.to_csv(DEST / f"{study}_detail.csv", index=False)
    equal = pd.concat(fixed, ignore_index=True)
    equal.to_csv(DEST / f"{study}_equal.csv", index=False)
    print(equal.groupby(["inputs", "scene_count"]).gain.agg(["min", "mean", "max"]).round(6))
    print(
        df[["inputs", "recipe", "brier", "gain", "lower", "upper", "improved", "gain_outside"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
