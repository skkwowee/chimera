"""Paired round-weighted scores for projected, mixture and marked processes."""

import numpy as np
import pandas as pd
from crocoiteeuclasegarnetscore16 import BOARD, distribution, load, losses, score
from crocoiteeuclasehelixproject16 import FILE as BASE
from crocoiteeuclaseindigolaw16 import FILE as LAW
from crocoiteeuclaseindigopath16 import FILE as PATH
from crocoiteeuclaseindigopath16 import OUT, SIDE, SPLITS


def common(v):
    return np.c_[v[:, :21], v[:, 31:35], v[:, 35:39]]


def bank(a, f, c, key):
    pp = {k[len(key) :]: common(f[k]) for k in f if k.startswith(key)}
    pp.update({k[len(key) :]: np.c_[a[k][:, :25], a[k][:, 34:]] for k in a if k.startswith(key)})
    pp["project"] = common(c[key + "project"])
    return pp


def targets(b):
    y = b["y"].any(2).astype(float)
    count = np.eye(3)[y.sum(1).astype(int).clip(max=2)]
    both = y[:, :5].any(1) & y[:, 5:].any(1)
    reply = b["lag"][np.arange(len(y)), b["killer"], None] <= np.arange(32, 129, 32)
    return y, distribution(y), count, both, reply


def costs(b, truth, x, board):
    y, target, count, both, reply = truth
    p = x[:, :10]
    mass = x[:, 10:21]
    return np.c_[
        ((p - y) ** 2).sum(1),
        ((p - y) @ SIDE) ** 2,
        ((mass - target) ** 2).sum(1),
        -np.log((mass * target).sum(1).clip(1e-12)),
        ((x[:, 21:24] - count) ** 2).sum(1),
        (x[:, 23] - count[:, 2]) ** 2,
        (x[:, 24] - both) ** 2,
        ((x[:, 25:] - reply) ** 2).mean(1),
        losses(b["win"], (mass * board).sum(1)),
    ]


NAMES = ["dead", "swing", "pmf", "log", "count", "multi", "both", "time", "win", "nll"]


def main():
    rows = []
    b, z, d, plan = load()
    truth = targets(b)
    with np.load(PATH) as a, np.load(LAW) as f, np.load(BASE) as c, np.load(BOARD) as board:
        for split in SPLITS:
            key = split + "_"
            pp = bank(a, f, c, key)
            values = {k: costs(b, truth, v, board[key + "base_table"]) for k, v in pp.items()}
            for ref, others in dict(
                project=list(pp),
                role=["local", "sham", "role_wrong", "global", "trade", "streak"],
                half=["mean", "post", "tilt", "tempo", "independent"],
            ).items():
                keys = dict.fromkeys([ref, *others])
                score(rows, d, {"all": plan["all"]}, split, "process", {k: values[k] for k in keys}, NAMES, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseindigoscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
