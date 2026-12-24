"""Test event probabilities alone and propagated through the fixed Arles composition."""

import numpy as np
import pandas as pd
from crocoiteeuclasearlesfit16 import data, folds, path, read
from crocoiteeuclasearleswarp16 import correction, wane
from crocoiteeuclaseavignonfield16 import cache
from crocoiteeuclasesateentime16 import OUT, compare
from crocoiteeuclasewanelaw16 import losses


def allocate(x, p):
    return np.c_[1 - p, x[:, 1:] * (p / x[:, 1:].sum(1))[:, None]]


def judge(key, name, tests, extra=None):
    b, d, src, n, f = data()
    bridge = read("bridge", path)
    net = read(key, cache)
    if extra is not None:
        net.update(extra)
    price = read("price", wane)
    parts = correction()
    y = read("price", path)["y"]
    obs = losses(f, 128)
    hit = np.eye(9)[obs @ np.array([3, 1])]
    rows = []
    for k, _, _ in folds(b, src):
        delta, apply = parts(k)
        cost = price[k + "slack128"]
        base = bridge[k + "cant"]
        cur = bridge[k + "diagonal"]
        vals = {}
        models = dict(cant=base, arles=cur)
        for label, p in net.items():
            if not label.startswith(k) or p.ndim != 2:
                continue
            tag = label[len(k) :]
            models[tag] = allocate(cur, p[: len(src), 0].astype(float))
            models["mix" + tag] = (cur + models[tag]) / 2
        for tag, x in models.items():
            adjust = ((x - base) * cost).sum(1)
            diff = x - hit
            vals[tag] = np.c_[
                diff[:, 0] ** 2,
                (diff**2).sum(1),
                (apply(delta + adjust) - y) ** 2,
                (apply(delta + adjust / 2) - y) ** 2,
            ]
        for scope, mask in [("all", y >= 0), ("multi", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
            compare(rows, d, n["r"], mask, 0, scope, k[:-1], vals, tests, ["event", "counts", "round", "half"])
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclaseavignon" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    judge(
        "net",
        "judge",
        [
            (prefix + tag + str(t), "arles")
            for prefix in ["", "mix"]
            for tag in ["single", "joint", "signal"]
            for t in [30, 60, 100]
        ],
    )
