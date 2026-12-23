"""One-step prediction versus fold rates and geometric nowcasts.
The latter have the extra frame's camera information."""

import numpy as np
import pandas as pd
from crocoiteaxinitereturn16 import FILE, NAMES, development, g, sample
from crocoiteaxiniteupdate16 import CAST, GRID, update
from crocoiteaxiniteupdate16 import FILE as NET
from crocoitebondscore16 import OUT, score, units
from crocoitecontestvalue16 import m


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(GRID) as r, np.load(CAST) as c, np.load(NET) as b:
        s = a["s"]
        q = a["q"]
        h = a["h"]
        j = a["j"]
        y = a["y"]
        groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, first=j == 1, double=a["double"], later=j >= 4))
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}
            costs = {k: (p - y) ** 2 for k, p in pp.items()}
            direct = costs.pop("direct")
            score(rows, d, groups, split, "predict", costs, NAMES, "full")
            score(
                rows,
                d,
                groups,
                split,
                "transfer",
                dict(full=costs["full"][:, 2:], direct=direct[:, 2:]),
                NAMES[2:],
                "full",
            )
            estimates = [update(r, b, c, split, t) for t in range(2, 9)]
            now = {
                k: np.stack([p[k] for p in estimates])[j - 1, h]
                for k in ("uniform", "local", "local_hard", "bare_hard", "frozen", "linear")
            }
            now["ahead"] = pp["full"][:, 0]
            now["zero"] = np.zeros(len(j))
            design = np.c_[np.ones(len(j)), j - 4, now["uniform"] * 4, now["frozen"], now["linear"]]
            for name in ("rate", "cal"):
                now[name] = np.zeros(len(j))
            for train, test in zip(tr[:, s[q]], te[:, s[q]], strict=True):
                now["rate"][test] = y[train, 0].mean()
                now["cal"][test] = m.expit(design[test] @ m.logistic(design[train], y[train, 0], penalty=10))
            # local and local_hard already use an outer-fold learner. Do not fit
            # another layer across those predictions.
            score(
                rows,
                d,
                groups,
                split,
                "now",
                {k: (p - y[:, 0])[:, None] ** 2 for k, p in now.items()},
                ["sight"],
                "rate",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteaxinitecompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
