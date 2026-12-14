"""Check whether count-supervised forecasts improve three conditional tasks."""

import numpy as np
import pandas as pd
from checkroles15 import contrasts
from compare15 import data
from integrate15 import offset
from scene15 import MODES
from swing15 import DEST, load_forecasts, weights


def main():
    d, labels, m = load_forecasts()
    frame, y, base, valid = data()
    grid = pd.read_csv(DEST / "scene.csv").set_index("recipe")
    assert list(grid.index) == list(MODES)
    with np.load(DEST / "refit.npz") as z:
        p = offset((base + z["change"].mean(0)[valid]) / 2, 0.1)
        a = offset(0.75 * m["candidate"]["direction"][valid, 1].astype(float) + 0.25 * z["side"].mean(0)[valid], 0.15)
    control = np.stack([p * (1 - a), 1 - p, p * a], axis=1)
    models = {"selected": control}
    for key in MODES:
        arr = np.load(DEST / f"scene-{key}.npy")
        assert arr.shape == (3, len(d), 3) and (arr >= 0).all()
        np.testing.assert_allclose(arr.sum(-1), 1, atol=1e-5)
        q = arr.mean(0)[valid]
        models[key] = q
        models[key + "_quarter"] = 0.75 * control + 0.25 * q
    changed = y == 1
    rows = []
    for key in ["selected", "independent", "marginal"]:
        for task, mask, t in [
            ("change", np.ones(len(y), bool), y),
            ("direction", changed, (labels[valid][changed] == 2).astype(int)),
        ]:
            preds = {}
            for name, q in models.items():
                total = q[:, 0] + q[:, 2]
                preds[name] = total if task == "change" else q[mask, 2] / total[mask].clip(min=1e-12)
            result = contrasts(frame[mask], t, preds, key)
            if task == "change":
                np.testing.assert_allclose(result.set_index("recipe").loc[grid.index, grid.columns], grid, atol=1e-12)
            rows.append(result.assign(control=key, task=task))
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(DEST / "scene_paired.csv", index=False)
    w = weights(frame)
    truth = labels[valid]
    values = []
    for key, q in models.items():
        values.append(
            dict(
                recipe=key,
                brier=w @ ((q - np.eye(3)[truth]) ** 2).sum(1),
                logloss=-w @ np.log(q[np.arange(len(q)), truth].clip(min=1e-12)),
            )
        )
    result = pd.DataFrame(values)
    result.to_csv(DEST / "scene_three.csv", index=False)
    print(
        table.query("control=='selected'")[["recipe", "task", "brier", "gain", "lower", "upper", "gain_outside"]]
        .round(6)
        .to_string(index=False)
    )
    print(result.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
