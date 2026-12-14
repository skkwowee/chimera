"""Compare matched six-network scene components in the leading team-excluded blend."""

from itertools import combinations

import numpy as np
import pandas as pd
from candidate15 import construct
from checkroles15 import contrasts
from integrate15 import summary
from sixscene15 import change, predictions, update
from swing15 import DEST, load_forecasts, weights


def main():
    d, y, m = load_forecasts()
    ref = m["candidate"]
    old = construct(ref)["both"]
    valid = y < 3
    w = weights(d)
    truth = np.eye(5)[y]
    grid = pd.read_csv(DEST / "localscene.csv").set_index("recipe")
    assert set(grid.index) == {"xyz", "short", "shortxyz"} and grid.index.is_unique
    sources = {"full": predictions()}
    for k in grid.index:
        a = np.load(DEST / f"localscene-{k}.npy")
        assert a.shape == (6, len(d), 3)
        np.testing.assert_allclose(a.sum(2), 1, atol=1e-5)
        sources[k] = a[:, :, [0, 2]].sum(2)
        np.testing.assert_allclose(
            weights(d[valid]) @ (sources[k].mean(0)[valid] - (y[valid] != 1)) ** 2, grid.loc[k, "brier"]
        )
    models = {k: update(old, a) for k, a in sources.items()}
    losses = {k: np.square(p - truth).sum(1) for k, p in models.items()}
    rows = []
    equal = []
    outside = d["map"].ne("nuke").to_numpy()
    for k in grid.index:
        result = summary(d, y, {**ref, "endpoint": models["full"]}, models[k])
        delta = losses["full"] - losses[k]
        np.testing.assert_allclose(result.gain, w @ delta)
        rows.append(result.assign(recipe=k, outside_gain=np.average(delta[outside], weights=w[outside])))
        gains = []
        for idx in combinations(range(6), 3):
            a = np.where(np.isin(np.arange(6), idx)[:, None], sources[k], sources["full"])
            gains.append(w @ (losses["full"] - np.square(update(old, a) - truth).sum(1)))
        equal.append(
            dict(
                recipe=k,
                minimum=min(gains),
                mean=np.mean(gains),
                maximum=max(gains),
                improved=sum(g > 0 for g in gains),
            )
        )
    table = pd.concat(rows, ignore_index=True)
    mixed = pd.DataFrame(equal)
    scores = contrasts(d[valid], (y[valid] != 1).astype(int), {k: change(p)[valid] for k, p in models.items()}, "full")
    for key, df in [("endpoint", table), ("equal", mixed), ("change", scores)]:
        df.to_csv(DEST / f"localscene_{key}.csv", index=False)
    print(table[["recipe", "candidate", "gain", "lower", "upper", "outside_gain", "improved"]].round(6))
    print(mixed.round(6))
    print(scores[["recipe", "brier", "ap", "gain", "gain_outside"]].round(6))


if __name__ == "__main__":
    main()
