"""Decompose opening identity gains at fixed probability of a kill by each side."""

import numpy as np
import pandas as pd
from worldopen16 import OUT, compare, fit, load


def main():
    rows = []
    for split in ["teams", "maps", "strict"]:
        meta, g, arrays, pairs, folds, use = load(split)
        p = np.mean([fit(arrays, g, folds, "directed", seed, pairs=pairs) for seed in (17, 43)], 0)
        full = p[:, 1:].reshape(pairs.shape)[:, :50, 0].reshape(-1, 2, 5, 5).astype(float)
        side = full.sum((2, 3), keepdims=True)
        shooter = full.sum(3, keepdims=True)
        victim = full.sum(2, keepdims=True)
        assert (side > 0).all()
        controls = {
            "joint": full,
            "independent": shooter * victim / side,
            "shooter": np.broadcast_to(shooter / 5, full.shape),
            "victim": np.broadcast_to(victim / 5, full.shape),
            "side": np.broadcast_to(side / 25, full.shape),
        }
        truth = pairs[:, :50, 0]
        for cond in [False, True]:
            scores = {}
            for key, v in controls.items():
                np.testing.assert_allclose(v.sum((2, 3), keepdims=True), side)
                a = v.reshape(-1, 50)
                if cond:
                    a = a / a.sum(1, keepdims=True)
                    err = ((a - truth) ** 2).sum(1)
                else:
                    err = ((a - truth) ** 2).sum(1) + (1 - a.sum(1) - pairs[:, 50, 0]) ** 2
                scores[key] = err[:, None]
            keep = use & (truth.sum(1) > 0) if cond else use
            compare(
                rows,
                meta,
                g,
                keep,
                320,
                "unique" if cond else "ten",
                split,
                scores,
                [("joint", k) for k in scores if k != "joint"],
                ["opening"],
            )
            if not cond:
                ref = pd.read_csv(OUT / f"worldopen16_{split}.csv")
                np.testing.assert_allclose(rows[-1]["one"], ref.loc[ref.endpoint == "opening", "one"], atol=1e-5)
    pd.DataFrame(rows).to_csv(OUT / "worldmarginal16.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
