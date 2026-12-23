"""Do intermediate sight labels help predict who damages whom?"""

import numpy as np
import pandas as pd
from crocoiteazuriteaudit16 import OUT, score, top, units
from crocoiteazuritechain16 import DUEL, FILE, development, sample


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(DUEL) as b:
        for k in ("s", "q", "u", "v", "y"):
            np.testing.assert_array_equal(a[k], b[k])
        frame = dict(r=z["r"][a["s"]])
        q = a["q"]
        y = a["y"][:, 5]
        masks = dict(all=q >= 0, new=~a["visible"], seen=a["visible"])
        groups = units(frame, q, masks)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            p = a[key + "full"].astype(float)
            seen = p[:, 1]
            probs = dict(
                direct=p[:, 0], previous=b[key + "full"][:, 5], base=a[key + "base"][:, 0], mute=a[key + "mute"][:, 0]
            )
            probs["sum"] = p[:, 2:4].sum(1).clip(0, 1)
            probs["norm"] = p[:, 2:4].sum(1) / p[:, 2:6].sum(1)
            probs["guard"] = p[:, 6:10].sum(1) / p[:, 6:14].sum(1)
            probs["marginal"] = seen * p[:, 2] / (p[:, 2] + p[:, 4]) + (1 - seen) * p[:, 3] / (p[:, 3] + p[:, 5])
            cost = {k: np.c_[(u - y) ** 2, -np.log(np.where(y, u, 1 - u).clip(1e-8))] for k, u in probs.items()}
            score(rows, d, groups, split, "hit", cost, ["brier", "log"], "direct")
            for scope, mask in masks.items():
                idx = np.unique(q[mask])
                group = units(frame, idx, {scope: idx >= 0})
                costs = {k: (1 - y[top(v, q, mask)])[:, None] for k, v in probs.items()}
                score(rows, d, group, split, "rank", costs, ["miss"], "direct")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteazuritevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
