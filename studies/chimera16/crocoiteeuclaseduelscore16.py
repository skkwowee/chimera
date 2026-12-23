"""Joint calibration and four-way outcomes for a selected opposing pair."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import score, units
from crocoiteeuclaseduelnet16 import OUT, development, sample
from crocoiteeuclaseduelrisk16 import FILE


def cost(x, y, target, p):
    other = x + y - 2 * p
    truth = target[:, 0]
    actual = target[:, 5] * 2 + target[:, 6]
    dist = np.c_[1 - x - y + p, y - p, x - p, p]
    assert dist.min() > -1e-7
    ix = np.arange(len(dist))
    return np.c_[
        (p - truth) ** 2,
        -np.log(np.where(truth, p, 1 - p).clip(1e-8)),
        (other - target[:, 3]) ** 2,
        ((dist - np.eye(4)[actual.astype(int)]) ** 2).sum(1),
        -np.log(dist[ix, actual.astype(int)].clip(1e-8)),
    ]


NAMES = ["both", "nll", "one", "joint", "joint_nll"]


def run(rows, a, d, z, split, pp):
    key = split + "_"
    q = a["q"]
    risk = a[key + "risk"]
    masks = dict(all=q >= 0, hot=risk >= 0.4, cold=risk < 0.4)
    groups = units(dict(r=z["r"][a["s"]]), q, masks)
    x, y, target = a[key + "x"], a[key + "y"], a[key + "targets"]
    costs = {k: cost(x, y, target, p) for k, p in pp.items()}
    start = len(rows)
    score(rows, d, groups, split, "risk", costs, NAMES, "strong")
    for row in rows[start:]:
        flag = masks[row["scope"]]
        name = row["design"].split("_vs_")[0]
        row.update(
            reads=flag.sum(),
            observed=target[flag, 0].mean(),
            forecast=pp[name][flag].mean(),
            reference=pp["strong"][flag].mean(),
            zeros=((pp[name][flag] == 0) & (target[flag, 0] > 0)).sum(),
        )


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        for split in ("strict", "teams", "maps"):
            key = split + "_joint_"
            run(rows, a, d, z, split, {k[len(key) :]: a[k] for k in a.files if k.startswith(key)})
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduelscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
