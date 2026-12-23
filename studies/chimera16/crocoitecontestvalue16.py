"""Integrate only predictions made outside the training partition.
Train odds conditional on realized label in training folds only."""

import numpy as np
import pandas as pd
from crocoitecontestjoint16 import FILE as JOINT
from crocoitecontestjoint16 import margin
from crocoitecontestscore16 import group, read
from crocoiteescrowvalue16 import OUT, design, development, g, m, sample, score, units
from crocoiteonairpair16 import degrees, events


def context(z, d, s, h, u):
    a = z["x"][s, np.searchsorted(z["off"], h)]
    live = a[:, :, 5] > 0
    rays = z["view"][s, np.searchsorted(z["hs"], h)]
    x = design(d, z, s, h, a, live, rays[:, :, :, None])
    ids, r = np.unique(z["r"][s], return_inverse=True)
    y = d.win.to_numpy()[z["r"][s]].astype(float)
    plan = units(dict(r=ids), r, dict(all=h >= 0, onset=h == 0, late=h == 32))
    i = z["i"][s]
    idx = np.arange(len(s))
    count = events(z)
    base = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    aim = rays * np.exp(-degrees(a) / 10) * (a[:, :, 14, None] <= 0)
    extra = []
    for k in ("take", "give", "shot", "step"):
        b = count(k, h[:, None] - 16, h[:, None], base) * live
        extra.extend([b[:, :5].sum(1), b[:, 5:].sum(1), b[idx, u], b[idx, i]])
    for j in (u, i):
        side = np.where(j < 5, 1.0, -1.0)
        extra.extend(
            [
                side * a[idx, j, 5] / 100,
                side * a[idx, j, 7] / 4500,
                side * aim[idx, j].max(1),
                side * aim[idx, :, j].max(1),
            ]
        )
    enriched = np.column_stack([x, *extra])
    return x, enriched, y, plan


def integrate(x, y, cv, labels, dim, penalty=120):
    direct = np.zeros(len(y))
    board = np.zeros((len(y), dim))
    label = np.eye(dim)[labels] if dim != 11 else (labels[:, None] - 5)
    for train, test in zip(*cv, strict=True):
        xx, st = m.transform(x, train)
        xt = st(x[test])
        direct[test] = m.expit(xt @ m.logistic(xx, y[train], penalty=penalty))
        beta = m.logistic(np.c_[xx, 4 * label[train]], y[train], penalty=penalty)
        k = label.shape[1]
        shift = beta[-k:] * 4
        if dim == 11:
            shift = shift * np.arange(-5, 6)
        board[test] = m.expit((xt @ beta[:-k])[:, None] + shift)
    return direct, board


def main():
    z = sample()
    d = development()[0]
    a = read()
    s, h, u = [a[k] for k in ("s", "h", "u")]
    x, enriched, y, plan = context(z, d, s, h, u)
    rows = []
    with np.load(JOINT) as f:
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, s], te[:, s]
            pm = {k: f[split + "_" + k].astype(float) for k in ("raw", "side", "coupled")}
            path = a[split + "_full"]
            for panel, mat in (("state", x), ("pressure", enriched)):
                direct, board = integrate(mat, y, cv, a["margin"], 11)
                pred = {k: (margin(p) * board).sum(1) for k, p in pm.items()}
                pred.update(direct=direct, neural=(path[:, 12:23] * board).sum(1))
                pred["mean"] = (pred["coupled"] + pred["neural"]) / 2
                pred["blend"] = (pred["mean"] + direct) / 2
                if panel == "pressure":
                    _, paths = integrate(mat, y, cv, a["path"], 8)
                    _, cells = integrate(mat, y, cv, a["cell"], 4)
                    pred["sequence"] = (path[:, :8] * paths).sum(1)
                    pred["cells"] = (group(pm["coupled"]) * cells).sum(1)
                    pred["flat"] = (a[split + "_direct"] * cells).sum(1)
                score(
                    rows,
                    d,
                    plan,
                    split,
                    panel,
                    {k: ((p - y) ** 2)[:, None] for k, p in pred.items()},
                    ["win"],
                    "direct",
                )
                score(
                    rows,
                    d,
                    plan,
                    split,
                    panel + "_dependence",
                    {k: ((pred[k] - y) ** 2)[:, None] for k in ("raw", "side", "coupled")},
                    ["win"],
                    "coupled",
                )
            print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoitecontestvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
