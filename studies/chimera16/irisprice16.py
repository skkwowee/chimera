"""Iris. Mirror the Heather count-conditional valuation at a common clock.
Keep prices fixed, marginalize over the forecasted losses and equally
blend with Access. All results development, both teams visible.
"""

import numpy as np
import pandas as pd
from gentianprice16 import evaluate
from heatherscore16 import OUT, SPLITS, count_law, development, first, load
from irisnet16 import MAIN, TEST
from irisscore16 import read


def main():
    z, _ = load()
    y = development()[0].win.to_numpy(float)
    rows = []
    for s in SPLITS:
        with np.load(OUT / f"heatherprice-{s}-local.npz") as f:
            i = f["idx"]
            np.testing.assert_array_equal(f["kills"], z["kills"][i])
            price = f["surface"]
            p = {k: f[k] for k in ("access", "gentian", "graph", "sequence")}
        controls = TEST if s == "strict" else ()
        for key in ("graph",) + MAIN + controls:
            j, held = read(z, s, key)
            np.testing.assert_array_equal(i, j)
            value = (count_law(held["dist"]) * price).sum(1)
            blend = (value + p["access"]) / 2
            if key == "graph":
                np.testing.assert_allclose(p[key], blend, atol=1.0e-9)
            p[key] = blend
        tests = [(ref, "cross") for ref in ("graph", "sequence", "access", "gentian", "lane", "partner") + controls]
        tests.extend([("graph", "lane"), ("graph", "partner"), ("lane", "partner")])
        b = np.arange(len(i))
        groups = dict(all=b, first=b[first(z["r"][i], z["tick"][i], -i)], pre=b[~z["plant"][i]], post=b[z["plant"][i]])
        for label, k in groups.items():
            evaluate(
                rows,
                s,
                "kill",
                label,
                z["frame"].iloc[i[k]].reset_index(drop=True),
                y[z["r"][i[k]]],
                {key: val[k] for key, val in p.items()},
                tests,
                np.ones(len(k)),
            )
            if label == "all":
                for a in rows[-len(tests) :]:
                    print(s, a["ref"], a["model"], a["base"], a["score"], a["low"], a["high"], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "irisprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
