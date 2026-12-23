"""Compare direct joint labels against independent event forecasts.
Evaluate conditional and unconditional actor selection separately."""

import numpy as np
import pandas as pd
from crocoiteagatepair16 import FILE, NAMES, NET, development, sample
from crocoiteagatescore16 import OUT, plans, score, units
from crocoiteonyxaudit16 import best, pool
from crocoiteonyxrank16 import OWNER, RAY, simple


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(NET) as b, np.load(OWNER) as o, np.load(RAY) as r:
        i = a["i"]
        q = a["q"]
        y = a["y"]
        frame = dict(r=z["r"][a["s"]])
        groups = units(frame, q[i], dict(all=i >= 0, new=~a["backup"][i], ready=a["initial"]))
        owner = plans(z, b)
        controls = simple(z, dict(i=i, u=a["u"], q=q, w=a["w"], s=a["s"], ready=a["initial"]), o, r)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}
            p = pp["full"]
            direct = b[key + "full"].astype(float)
            score(rows, d, groups, split, "pair", {k: (v - y) ** 2 for k, v in pp.items()}, NAMES, "full")
            signals = {k: v[:, 0] for k, v in pp.items()}
            signals.update(product=p[:, 1] * direct[i, 0], same=p[:, 1] * p[:, 6])
            scores = {k: (v - y[:, 0])[:, None] ** 2 for k, v in signals.items()}
            score(rows, d, groups, split, "factored", scores, ["near"], "full")
            hit = b["y"][:, 2] > 0
            eligible = units(frame, q, dict(event=hit, new=hit & ~b["backup"]))
            ranks = {**signals, **controls, "cover": p[:, 1]}
            costs = {k: (1 - y[best(v, i), 0])[:, None] for k, v in ranks.items()}
            score(rows, d, eligible, split, "actor", costs, ["miss"], "full")
            lane = dict(direct=direct[:, 2], marginal=direct[:, 0] * direct[:, 3], no_project=b[key + "base"][:, 2])
            for k in ("full", "base", "product"):
                lane[k] = pool(signals[k], i)[:, 1]
            lane["split"] = direct[:, 0] * pool(p[:, 1], i)[:, 1]
            score(
                rows,
                d,
                owner,
                split,
                "lane",
                {k: (v - hit)[:, None] ** 2 for k, v in lane.items()},
                ["relief"],
                "direct",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteagateaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
