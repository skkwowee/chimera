"""Compare forecast chains and actor assignment against trajectory rules."""

import numpy as np
import pandas as pd
from crocoiteonyxfollow16 import FILE, NAMES, OWNER, RAY, development, sample
from crocoiteonyxrank16 import OUT, best, score, simple, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(OWNER) as b, np.load(RAY) as r:
        for f in (b, r):
            np.testing.assert_array_equal(a["s"], f["s"])
        i = a["i"]
        q = a["q"]
        frame = dict(r=z["r"][a["s"]])
        groups = units(frame, q[i], dict(all=i >= 0, fresh=~a["backup"][i]))
        y = a["y"]
        controls = simple(z, a, b, r)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}
            cost = {k: (v - y) ** 2 for k, v in pp.items()}
            score(rows, d, groups, split, "pair", cost, NAMES, "full")
            joint = {k: (v[:, 5:8] - y[:, 5:8]) ** 2 for k, v in pp.items() if k == "full"}
            p = pp["full"]
            joint["product"] = (p[:, 1:2] * p[:, 2:5] - y[:, 5:8]) ** 2
            score(rows, d, groups, split, "product", joint, NAMES[5:8], "full")
            for col in (1, 5, 6, 8):
                yes = np.bincount(i, weights=y[:, col]) > 0
                scope = units(frame, q, dict(taken=yes, new=yes & ~a["backup"]))
                ranks = dict(controls)
                ranks.update({k: v[:, col] for k, v in pp.items()})
                ranks["response_only"] = p[:, 1]
                costs = {k: (1 - y[best(v, i), col])[:, None] for k, v in ranks.items()}
                score(rows, d, scope, split, "rank", costs, [NAMES[col]], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteonyxcompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
