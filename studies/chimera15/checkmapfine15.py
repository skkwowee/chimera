"""Measure fine labels at fixed seed count under map and team exclusions."""

import numpy as np
import pandas as pd
from checkroles15 import contrasts
from compare15 import data
from swing15 import DEST, weights


def main():
    d, y, _, valid = data()
    direct = np.concatenate([np.load(DEST / f"{p}-full.npy") for p in ("transfer", "maprepeat")])[:, valid]
    scene = np.concatenate([np.load(DEST / f"{p}-full.npy") for p in ("mapscene", "mapsceneagain")])
    fine = np.load(DEST / "mapfine-partial.npy")
    assert fine.shape == scene.shape == (6, len(valid), 3)
    np.testing.assert_allclose(fine.sum(2), 1, atol=1e-5)
    paired = []
    rows = []
    for block, idx in [("first", slice(0, 3)), ("second", slice(3, 6)), ("six", slice(None))]:
        a, b = [v[idx].mean(0)[valid][:, [0, 2]].sum(1) for v in (scene, fine)]
        p = direct[idx].mean(0)
        models = {"direct": p, "scene": a, "fine": b, "oldblend": 0.75 * p + 0.25 * a, "newblend": 0.75 * p + 0.25 * b}
        for ref in ["scene", "oldblend", "direct"]:
            paired.append(contrasts(d, y, models, ref).assign(block=block, reference=ref))
        w = weights(d)
        for name in sorted(set(d["map"])):
            mask = d["map"].eq(name).to_numpy()
            scores = {k: np.average((y[mask] - q[mask]) ** 2, weights=w[mask]) for k, q in models.items()}
            rows.append(dict(block=block, map=name, windows=mask.sum(), **scores))
    table = pd.concat(paired, ignore_index=True)
    table.to_csv(DEST / "mapfine_paired.csv", index=False)
    pd.DataFrame(rows).to_csv(DEST / "mapfine_maps.csv", index=False)
    print(
        table.query("(recipe=='fine' and reference=='scene') or (recipe=='newblend' and reference!='scene')")[
            ["block", "recipe", "reference", "brier", "gain", "lower", "upper", "improved"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
