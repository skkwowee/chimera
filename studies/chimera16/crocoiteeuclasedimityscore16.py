"""Decompose first damage attribution into event mass, side and exact slot."""

import numpy as np
import pandas as pd
from crocoiteeuclasedimitycache16 import data
from crocoiteeuclasedimityfan16 import store as dimity
from crocoiteeuclasepoplinfit16 import folds, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefuture16 import OUT


def add(f, x):
    return np.bincount(2 * f["h"] + f["j"] // 5, x).reshape(-1, 2)


def losses(f, q, y):
    d = q - y
    side = add(f, d)
    event = side.sum(1) ** 2
    return np.c_[event, event + (side**2).sum(1), event + add(f, d**2).sum(1)]


def assess(name, models, y, tests):
    b, d, src, n, g, *_ = data()
    f = read("field", store)
    r = n["r"]
    h = f["h"]
    multiple = g["live"].reshape(-1, 2, 5).sum(2).min(1) > 1
    rows = []
    for k, _, _ in folds(b, src):
        p = {key[len(k) :]: q for key, q in models.items() if key.startswith(k)}
        vals = {key: losses(f, q, y)[: len(src)] for key, q in p.items()}
        for scope, mask in [("all", r >= 0), ("multiple", multiple)]:
            compare(rows, d, r, mask, 0, scope, k[:-1], vals, tests, ["time", "side", "slot"])
        occur = np.bincount(h, y) > 0
        side = add(f, y)
        for scope in ["source", "team"]:

            def cond(q, scope=scope, side=side):
                mass = add(f, q)
                denom = mass[h, f["j"] // 5] if scope == "source" else mass.sum(1)[h]
                value = add(f, (q / denom - y) ** 2)
                return ((value * side).sum(1) if scope == "source" else value.sum(1))[: len(src), None]

            vals = {key: cond(q) for key, q in p.items()}
            compare(rows, d, r, occur[: len(src)], 0, scope, k[:-1], vals, tests, ["given"])
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclasedimity" + name + ".csv"), index=False, float_format="%.10f")


def main():
    q = read("support", dimity)
    q.update(read("sequence", store))
    f = read("field", store)
    tests = [("rayrange", "linedrift"), ("both", "rayrange"), ("both", "wrong"), ("both", "linedrift"), ("all", "both")]
    for name, j in [("early", 0), ("late", 1)]:
        assess(name, {k: v[:, j] for k, v in q.items()}, f["y"][:, j].astype(float), tests)


if __name__ == "__main__":
    main()
