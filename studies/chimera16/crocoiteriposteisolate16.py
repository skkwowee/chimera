"""Directional bearing channel controls with fixed team context."""

import numpy as np
import pandas as pd
from crocoiteriposteangle16 import FILE
from crocoiteripostecompare16 import OUT, TABLE, development, errors, get, price, project, sample, score, truth, units
from crocoiteriposteupdate16 import FILE as STEP


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(STEP) as earlier, np.load(TABLE) as a:
        b = get(earlier, 32)
        s = b["s"]
        np.testing.assert_array_equal(f["s"], s)
        ix = np.searchsorted(a["s"], s)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        view = z["view"][s, 7]
        masks = dict(
            all=s >= 0, new=(view & ~z["view"][s, 3]).any((1, 2)), clear=view.any((1, 2)), screen=~view.any((1, 2))
        )
        groups = units(dict(r=ids), r, masks)
        y = truth(b)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            models = {k[len(key) :]: f[k].astype(float) for k in f.files if k.startswith(key)}
            models["prior"] = b[key + "full"].astype(float)
            models["mean"] = (models["full"] + models["prior"]) / 2
            costs = {}
            for k, v in models.items():
                pred = project(v, b["feed"])
                odds = price(a[split][ix], pred["path"], a["illegal"][ix])
                costs[k] = np.c_[errors(y, pred), (odds - a["y"][ix]) ** 2]
            score(rows, d, groups, split, "bearing", costs, list(y) + ["win"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteriposteisolate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
