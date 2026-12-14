"""Do forecasts distinguish teammates at comparable distance and recent speed?"""

import numpy as np
import pandas as pd
from compare15 import data
from swing15 import DEST, weights
from transitions15 import targets


def compare(models):
    from features14 import development

    frame, _, _, valid = data()
    d, h, r, _ = development()
    labels, idx = targets(d, h, r)
    labels = labels[frame.index, :, 1]
    route = r[frame.index, -1, :, 2] * 1500
    distance = np.linalg.norm(h[frame.index, -1, :, :3] - h[frame.index, -3, :, :3], axis=-1)
    active = h[frame.index, -1, :, 5] > 0
    np.testing.assert_array_equal(labels >= 0, active & (idx[frame.index, None] >= 0))
    a, b = np.triu_indices(10, 1)
    same = a // 5 == b // 5
    a, b = a[same], b[same]
    close = np.abs(route[:, a] - route[:, b]) <= 150
    speed = np.abs(distance[:, a] - distance[:, b]) <= 50
    first, second = models
    output = []
    for task in ["status", "movement"]:
        t = labels.clip(max=1) if task == "status" else np.where(labels > 0, labels, -1)
        allowed = (t[:, a] >= 0) & (t[:, b] >= 0) & (t[:, a] != t[:, b])
        for subset, mask in [("all", allowed), ("route", allowed & close), ("route_motion", allowed & close & speed)]:
            i, k = np.where(mask)
            u, v = a[k], b[k]
            count = np.bincount(i, minlength=len(frame))
            keep = count > 0
            w = weights(frame[keep])
            scores = {}
            for name, prob in models.items():
                p = np.stack([prob[..., 0], prob[..., 1:].sum(-1)], -1) if task == "status" else prob
                logp = np.log(p.clip(1e-10, 1))
                observed = logp[i, u, t[i, u]] + logp[i, v, t[i, v]]
                swap = logp[i, u, t[i, v]] + logp[i, v, t[i, u]]
                hit = (observed > swap) + 0.5 * (observed == swap)
                scores[name] = np.bincount(i, weights=hit, minlength=len(frame))[keep] / count[keep]
            gain = (scores[first] - scores[second]) * w
            group = pd.Series(gain).groupby(frame.series.to_numpy()[keep]).sum()
            output.append(
                dict(
                    task=task,
                    subset=subset,
                    pairs=len(i),
                    windows=keep.sum(),
                    series=len(group),
                    improved=(group > 0).sum(),
                    **{key: w @ value for key, value in scores.items()},
                )
            )
    result = pd.DataFrame(output)
    return result


def main():
    _, _, _, valid = data()
    models = {}
    for key in ["transition", "shuffle"]:
        with np.load(DEST / f"transitions-{key}.npz") as z:
            models[key] = z["players"][valid, :, 1]
    result = compare(models)
    ref = pd.read_csv(DEST / "transitions_players.csv").query("seconds==5")
    for row in result.query("subset=='all'").itertuples():
        task = "active" if row.task == "status" else row.task
        for model in models:
            np.testing.assert_allclose(
                getattr(row, model), ref[(ref.task == task) & (ref.recipe == model)].accuracy.item()
            )
    result.to_csv(DEST / "matchedplayers.csv", index=False)
    print(result.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
