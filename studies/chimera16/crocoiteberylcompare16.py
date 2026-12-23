"""Score first engagement, timing, fast trade, path and win jointly."""

import numpy as np
import pandas as pd
from crocoiteberylnet16 import FILE, development, sample
from crocoitegarnetprice16 import TABLE, price
from crocoiteopalpeek16 import FILE as PEEK
from crocoitepinchscore16 import OUT, project, score, truth, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(PEEK) as old, np.load(TABLE) as bank:
        s = f["s"]
        v = old
        ix = np.searchsorted(bank["s"], s)
        np.testing.assert_array_equal(bank["s"][ix], s)
        np.testing.assert_array_equal(v["s"], s)
        y = truth(f)
        win = bank["y"][ix]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        plan = units(
            dict(r=ids),
            r,
            dict(
                all=s >= 0,
                clear=z["view"][s, 7].any((1, 2)),
                fog=z["veil"][s, 7].any((1, 2)),
                flash=((z["x"][s, 8, :, 14] > 0) & (z["x"][s, 8, :, 5] > 0)).any(1),
            ),
        )
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            base = v[key + "split"].astype(float)
            pred = {k[len(key) :]: f[k].astype(float) for k in f.files if k.startswith(key)}
            pred.update(pair=base, blend=(pred["project"] + base) / 2)
            costs = {}
            names = ["edge", "first", "fast", "trade", "path", "respond"]
            for mode, val in pred.items():
                p = project(val, v["feed"])
                prob = price(bank[split][ix], p["path"], bank["illegal"][ix])
                costs[mode] = np.column_stack(
                    [((p[k] - y[k]) ** 2).reshape(len(s), -1).sum(1) for k in names] + [(prob - win) ** 2]
                )
            for ref in ("project", "pair"):
                score(rows, d, plan, split, "duel", costs, names + ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteberylcompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
