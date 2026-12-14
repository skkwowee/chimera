"""Locate conditional direction error by observable roster and time context."""

import numpy as np
import pandas as pd
from candidate15 import construct
from sixscene15 import change, predictions, update
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import ROOT

    d, y, m = load_forecasts()
    ref = m["candidate"]
    leading = update(construct(ref)["both"], predictions())
    changed = np.isin(y, [0, 2])
    w = weights(d[changed])
    t = (y[changed] == 2).astype(float)
    h = np.load(ROOT / "history.npy", mmap_mode="r")[changed, -1]
    live = (h[:, :, 5] > 0).reshape(-1, 2, 5)
    counts = live.sum(2)
    scene = np.concatenate([np.load(DEST / f"{k}-marginal.npy") for k in ("scene", "repeatscene")])[:, changed]

    def direction(a):
        return a[..., 2] / (a[..., 0] + a[..., 2])

    probs = {
        "lead": direction(leading[changed]),
        "pool18": ref["direction"][changed, 1].astype(float),
        "scene": direction(scene.mean(0)),
        "mean_side": direction(scene).mean(0),
    }
    masks = {
        "balance": np.sign(counts[:, 0] - counts[:, 1]),
        "ten": live.all((1, 2)).astype(int),
        "objective": (h[:, 0, 13] > 0).astype(int),
        "seconds": np.digitize(d.seconds.to_numpy()[changed], [30, 60, 90]),
        "change_probability": np.digitize(change(leading)[changed], [0.25, 0.5, 0.75]),
    }
    rows = []
    for axis, group in masks.items():
        for k in np.unique(group):
            take = group == k
            wt = w[take] / w[take].sum()
            row = dict(axis=axis, group=int(k), windows=int(take.sum()), mass=w[take].sum(), actual=wt @ t[take])
            for name, q in probs.items():
                row[name + "_mean"] = wt @ q[take]
                row[name + "_brier"] = wt @ (q[take] - t[take]) ** 2
            row["gap_contribution"] = row["mass"] * (row["scene_brier"] - row["lead_brier"])
            rows.append(row)
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(table.groupby("axis").mass.sum(), 1)
    np.testing.assert_allclose(
        table.groupby("axis").gap_contribution.sum(), w @ ((probs["scene"] - t) ** 2 - (probs["lead"] - t) ** 2)
    )
    table.to_csv(DEST / "directiongap.csv", index=False)
    print(
        table[["axis", "group", "windows", "mass", "actual", "lead_mean", "scene_mean", "gap_contribution"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
