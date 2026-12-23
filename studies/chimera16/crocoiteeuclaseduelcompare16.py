"""Evaluate full death distributions and transfer dependence at fixed marginals."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelchain16 import NET, RISK, THIRD, combine
from crocoiteeuclasedueljoint16 import FILE
from crocoiteeuclaseduelrisk16 import odds
from crocoiteeuclaseduelscore16 import OUT, development, sample, score, units


def dist(x, y, p):
    return np.c_[1 - x - y + p, y - p, x - p, p]


def convert(p):
    return np.c_[p[:, 4], p[:, 2], p[:, 3], p[:, :2].sum(1)]


def forecasts(a, b, f, joint, split):
    key = split + "_"
    ix = a[key + "index"]
    x, y = a[key + "x"], a[key + "y"]
    targets = a[key + "targets"]
    truth = dist(targets[:, 5], targets[:, 6], targets[:, 0])
    _, chain = combine(a, b, f, split)
    pp = {name: dist(x, y, chain[name]) for name in ("strong", "independent", "pooled")}
    for mode in ("full", "solo", "wrong", "freeze", "repeat", "a", "b"):
        pp[mode] = convert(joint[key + mode][ix].astype(float))
    pp["flat"] = 0.5 * (pp["full"] + pp["repeat"])
    pp["tree"] = 0.5 * (pp["a"] + pp["b"])
    pp["joint"] = 0.5 * (pp["flat"] + pp["tree"])
    pp["mix"] = 0.5 * (pp["strong"] + pp["joint"])
    for name in ("joint", "flat", "tree"):
        d = pp[name].clip(1e-9)
        ratio = d[:, 0] * d[:, 3] / (d[:, 1] * d[:, 2])
        pp["transfer_" + name] = dist(x, y, odds(x, y, ratio))
    pp["constant"] = dist(x, y, odds(x, y, 0.1))
    for p in pp.values():
        assert p.min() > -1e-6
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    return truth, pp


def loss(p, y):
    both = p[:, 3]
    return np.c_[
        ((p - y) ** 2).sum(1),
        -(np.log(p.clip(1e-8)) * y).sum(1),
        (both - y[:, 3]) ** 2,
        (p[:, 0] - y[:, 0]) ** 2,
        ((p[:, 2] + p[:, 3] - y[:, 2] - y[:, 3]) ** 2 + (p[:, 1] + p[:, 3] - y[:, 1] - y[:, 3]) ** 2) / 2,
    ]


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(RISK) as a, np.load(THIRD) as b, np.load(NET) as f, np.load(FILE) as joint:
        for k in ("s", "q", "j", "t", "u", "v", "y"):
            np.testing.assert_array_equal(f[k], joint[k])
        q = a["q"]
        for split in ("strict", "teams", "maps"):
            truth, pp = forecasts(a, b, f, joint, split)
            groups = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0, hot=a[split + "_risk"] >= 0.4))
            costs = {k: loss(p, truth) for k, p in pp.items()}
            for ref in ("strong", "joint"):
                score(rows, d, groups, split, ref, costs, ["joint", "nll", "both", "neither", "marginal"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduelcompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
