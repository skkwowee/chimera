"""Separate standalone and blended feature effects for both conditional targets."""

import numpy as np
import pandas as pd
from compare15 import data, evaluate
from integrate15 import offset
from roles15 import DROP
from sequence15 import EPOCHS
from swing15 import DEST, load_forecasts, weights


def contrasts(frame, y, models, control="control"):
    result = evaluate(frame, y, models[control], models)
    use = frame["map"].ne("nuke").to_numpy()
    w = weights(frame)[use]
    result["outside_nuke"] = [np.average((p[use] - y[use]) ** 2, weights=w) for p in models.values()]
    result["gain_outside"] = result.loc[result.recipe == control, "outside_nuke"].item() - result.outside_nuke
    return result


def main():
    frame, y, base, valid = data()
    d, labels, m = load_forecasts()
    changed = np.isin(labels, [0, 2])
    direction = (labels[changed] == 2).astype(int)
    side = m["candidate"]["direction"][changed, 1].astype(float)
    grid = pd.read_csv(DEST / "rolesides.csv").set_index(["recipe", "share"])
    assert grid.index.is_unique and len(grid) == 19 and np.isfinite(grid.select_dtypes("number")).all().all()
    records = []
    for task, mask, f, t, p in [("change", valid, frame, y, base), ("direction", changed, d[changed], direction, side)]:
        models = {}
        for name in ["control", *DROP]:
            if task == "change":
                key = "rep-17-1-1" if name == "control" else f"roles-17-1-1-{name}"
                a = np.load(DEST / f"{key}.npy")[:, EPOCHS.index(12)]
                assert a.shape == (3, len(d))
            else:
                key = "ratedirection-17-teams" if name == "control" else f"roledirection-17-{name}"
                a = np.load(DEST / f"{key}.npy")[:, EPOCHS.index(8) if name == "control" else 0]
                assert a.shape == (6, len(d))
            assert np.all((a >= 0) & (a <= 1))
            models[name] = a.mean(0)[mask]
            if task == "direction" and name != "control":
                for share in (0.25, 0.5, 1):
                    prob = (1 - share) * p + share * models[name]
                    np.testing.assert_allclose(weights(f) @ (prob - t) ** 2, grid.loc[(key, share), "brier"])
        for mode in ("standalone", "blend"):
            test = models
            if mode == "blend":
                test = {
                    k: (p + v) / 2 if task == "change" else offset(0.75 * p + 0.25 * v, 0.15) for k, v in models.items()
                }
            result = contrasts(f, t, test).assign(task=task, mode=mode)
            records.append(result)
    table = pd.concat(records, ignore_index=True)
    np.testing.assert_allclose(
        table.query("task=='direction' and mode=='blend' and recipe=='control'").brier, 0.20696409763131687
    )
    table.to_csv(DEST / "roles_paired.csv", index=False)
    print(
        table.query("mode=='blend'")[["task", "recipe", "brier", "gain", "lower", "upper", "gain_outside", "improved"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
