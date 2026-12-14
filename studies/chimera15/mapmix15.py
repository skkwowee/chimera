"""Compare equal-size mixtures of short relative and full scene histories on excluded maps."""

from itertools import combinations

import numpy as np
import pandas as pd
from checkroles15 import contrasts
from compare15 import data
from swing15 import DEST, weights


def main():
    d, y, _, valid = data()
    short = np.concatenate([np.load(DEST / f"{key}-shortxyz.npy") for key in ("mapscene", "mapsceneagain")])
    full = np.load(DEST / "mapfine-partial.npy")
    a, b = [q[:, :, [0, 2]].sum(2)[:, valid] for q in (short, full)]
    assert a.shape == b.shape == (6, len(y))
    models = {"short": a.mean(0), "fine": b.mean(0), "all": (a + b).mean(0) / 2}
    w = weights(d)
    rows = []
    for n in range(7):
        for subset in combinations(range(6), n):
            p = np.where(np.isin(np.arange(6), subset)[:, None], b, a).mean(0)
            rows.append(dict(full=n, selected="".join(str(i) for i in subset), brier=w @ (y - p) ** 2))
            if subset == (0, 1, 2) or subset == (3, 4, 5):
                models["first" if 0 in subset else "second"] = p
    table = pd.DataFrame(rows)
    paired = contrasts(d, y, models, "short")
    np.testing.assert_allclose(table.loc[table.full.isin([0, 6]), "brier"], paired.brier[:2])
    assert len(table) == 64
    table.to_csv(DEST / "mapmix.csv", index=False)
    paired.to_csv(DEST / "mapmix_paired.csv", index=False)
    print(paired[["recipe", "brier", "gain", "lower", "upper", "improved"]].round(6))
    print(table.groupby("full").brier.agg(["min", "mean", "max"]).round(6))


if __name__ == "__main__":
    main()
