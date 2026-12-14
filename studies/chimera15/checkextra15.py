"""Compare double-pass scene models to matched dropout and single-pass controls."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checkroles15 import contrasts
from integrate15 import summary
from sixscene15 import change, update
from swing15 import DEST, load_forecasts


def main(prefix="prefix"):
    d, y, m = load_forecasts()
    old = construct(m["candidate"])["both"]
    single = {"prefix": "scene", "consistency": "repeatscene"}[prefix]
    grid = pd.read_csv(DEST / f"{prefix}_endpoint.csv").set_index("recipe")
    assert len(grid) == 4 and grid.index.is_unique
    files = {k: f"{prefix}-{k}" for k in grid.index}
    files["single"] = single + "-marginal"
    preds = {k: update(old, np.load(DEST / f"{v}.npy")[:, :, [0, 2]].sum(2)) for k, v in files.items()}
    valid = y < 3
    rows = []
    changes = []
    for ctrl in ["single", "duplicate"]:
        changes.append(
            contrasts(
                d[valid], (y[valid] != 1).astype(int), {k: change(p)[valid] for k, p in preds.items()}, ctrl
            ).assign(control=ctrl)
        )
        for key in grid.index:
            if ctrl == key:
                continue
            row = summary(d, y, {**m["candidate"], "endpoint": preds[ctrl]}, preds[key])
            np.testing.assert_allclose(row.candidate, grid.loc[key, "candidate"])
            rows.append(row.assign(recipe=key, reference=ctrl))
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(DEST / f"{prefix}_matched.csv", index=False)
    pd.concat(changes, ignore_index=True).to_csv(DEST / f"{prefix}_matched_change.csv", index=False)
    print(
        table[["reference", "recipe", "candidate", "gain", "lower", "upper", "improved"]]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
