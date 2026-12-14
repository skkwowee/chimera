"""Replace only conditional change at a fixed 25% weight on the scene model."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checkroles15 import contrasts
from compose15 import replace
from integrate15 import summary
from swing15 import DEST, load_forecasts, weights


def main(prefix="scene"):
    d, y, m = load_forecasts()
    ref = m["candidate"]
    p = construct(ref)["both"]
    change = p[:, [0, 2]].sum(1) / p[:, :3].sum(1)
    valid = y < 3
    table = pd.read_csv(DEST / f"{prefix}.csv").set_index("recipe")
    assert table.index.is_unique and len(table) == (6 if prefix == "repeatscene" else 4)
    models = {"selected": change[valid]}
    rows = []
    without = d["map"].ne("nuke").to_numpy()
    w = weights(d)[without]
    for key in table.index:
        arr = np.load(DEST / f"{prefix}-{key}.npy")
        assert arr.shape == (3, len(y), 3) and (arr >= 0).all()
        np.testing.assert_allclose(arr.sum(-1), 1, atol=1e-5)
        q = arr.mean(0)[:, [0, 2]].sum(1)
        np.testing.assert_allclose(weights(d[valid]) @ (q[valid] - (y[valid] != 1)) ** 2, table.loc[key, "brier"])
        prob = 0.75 * change + 0.25 * q
        models[key] = prob[valid]
        out = replace(p, prob)
        delta = ((p - np.eye(5)[y]) ** 2 - (out - np.eye(5)[y]) ** 2).sum(1)
        result = summary(d, y, {**ref, "endpoint": p}, out)
        np.testing.assert_allclose(weights(d) @ delta, result.gain.iloc[0], atol=1e-12)
        rows.append(result.assign(recipe=key, outside_gain=np.average(delta[without], weights=w)))
    endpoint = pd.concat(rows, ignore_index=True)
    result = contrasts(d[valid], (y[valid] != 1).astype(int), models, "selected")
    if prefix == "scene":
        expected = (
            pd.read_csv(DEST / "scene_paired.csv").query("task=='change' and control=='selected'").set_index("recipe")
        )
        for row in result.iloc[1:].itertuples():
            np.testing.assert_allclose(row.brier, expected.loc[row.recipe + "_quarter", "brier"])
    result.to_csv(DEST / f"{prefix}_change.csv", index=False)
    endpoint.to_csv(DEST / f"{prefix}_endpoint.csv", index=False)
    print(
        result[["recipe", "brier", "gain", "lower", "upper", "gain_outside", "recall_at_two_thirds"]]
        .round(6)
        .to_string(index=False)
    )
    print(
        endpoint[["recipe", "candidate", "gain", "lower", "upper", "improved", "outside_gain"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
