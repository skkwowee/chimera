"""Integrate held return probabilities against train-only winner prices."""

import numpy as np
import pandas as pd
from crocoiteeuclaseflankprice16 import FILE as PRICE
from crocoiteeuclaseflankscore16 import DATA, NET, OUT, SPLITS, development, plans, sample, score
from crocoiteeuclaseflankteam16 import FILE as TEAM


def losses(y, p):
    p = p.clip(1e-8, 1 - 1e-8)
    return np.c_[(p - y) ** 2, -y * np.log(p) - (1 - y) * np.log1p(-p)]


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(DATA) as data, np.load(NET) as f, np.load(TEAM) as a, np.load(PRICE) as c:
        b = dict(data)
        plan, _ = plans(z, b)
        for split in SPLITS:
            key = split + "_"
            bank = {k: a[key + k].sum(1) for k in ("rich", "core", "cue", "hit", "rotate", "old", "gear")}
            bank.update({k: f[key + k].sum(1) for k in ("move", "near", "full", "wrong")})
            direct = {k: c[key + k][:, 0] for k in ("state", "pressure", "motion")}
            y = b["win"]
            score(rows, d, plan, split, "direct", {k: losses(y, v) for k, v in direct.items()}, ["win", "nll"], "state")
            for name, v in direct.items():
                low, high = c[key + name][:, 1:].T
                pp = {k: losses(y, low + r * (high - low)) for k, r in bank.items()}
                pp["direct"] = losses(y, v)
                score(rows, d, plan, split, name, pp, ["win", "nll"], "direct")
                score(
                    rows,
                    d,
                    {"all": plan["all"]},
                    split,
                    name,
                    {k: pp[k] for k in ("cue", "hit", "rich", "full", "rotate", "old")},
                    ["win", "nll"],
                    "full",
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseflankwin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
