"""Score target-wise and competing outcomes, including step-available rounds."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitespodumenenet16 import FILE, NAMES, development, sample


def normalize(v):
    return v / v.sum(1, keepdims=True).clip(1e-10)


def branch_cost(y, p):
    p = normalize(p[:, :5].astype(float))
    return np.c_[
        ((p - y[:, :5]) ** 2).sum(1),
        -(np.log(p.clip(1e-10)) * y[:, :5]).sum(1),
        (p[:, 0] + p[:, 1] - y[:, 6]) ** 2,
        (1 - p[:, 4] - y[:, 7]) ** 2,
    ]


BRANCH = ["joint", "nll", "kill", "engage"]


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(OUT / "demosound-local.npz") as b:
        q, s = a["q"], a["s"]
        y = a["y"]
        available = b["available"][z["r"][s[q]]].astype(bool)
        masks = dict(all=q >= 0, sound=available, others=(a["u"] != z["p"][s[q]]) & available)
        groups = units(dict(r=z["r"][s]), q, masks)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}
            costs = {k: (p - y) ** 2 for k, p in pp.items() if k not in ("direct", "branches")}
            score(rows, d, groups, split, "actor", costs, NAMES, "full")
            score(
                rows,
                d,
                groups,
                split,
                "direct",
                {k: (pp[k][:, 5:] - y[:, 5:]) ** 2 for k in ("full", "direct")},
                NAMES[5:],
                "full",
            )
            score(
                rows,
                d,
                groups,
                split,
                "branch",
                {k: branch_cost(y, p) for k, p in pp.items() if k != "direct"},
                BRANCH,
                "full",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitespodumenescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
