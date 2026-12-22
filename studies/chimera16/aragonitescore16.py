"""Aragonite. Price the next exchange at +2s. Development only.

Train on current resources and site pressure, then refit conditional
on which side loses a player and the trade flag. Average all branches
in held series. Bootstrap fixed predictions. Clocks overlap.
"""

import numpy as np
import pandas as pd
from aragonitefire16 import FILE as GPU
from aragonitefire16 import OUT, development, groups, read
from competition16 import degrees
from orpimentscore16 import assess, gather
from rhodonitecue16 import expit, logistic

FILE = OUT / "aragonitescore-review-local.npz"


def load():
    z = read()
    ix = z["age"] == 128
    return {k: v[ix] for k, v in z.items()}


def complete(q):
    v = q.reshape(len(q), -1)
    return np.c_[v, 1 - v.sum(1)]


def design(z):
    live = z["live"]
    cur = z["x"][:, 0]
    kit = z["kit"]
    one = live.reshape(-1, 2, 5).sum(2)
    gap = one[:, 0] - one[:, 1]
    hp = cur[:, :, 5] / 100
    gear = cur[:, :, 7] / 4800
    near = np.exp(-z["dist"][:, 0] / 650)
    stock = (
        np.stack(
            [
                hp,
                gear,
                cur[:, :, 6] / 100,
                kit[:, :, 1],
                kit[:, :, 2],
                kit[:, :, 6],
                kit[:, :, 7:10].sum(2),
                cur[:, :, 14] > 0,
                near.max(1),
            ],
            2,
        )
        * live[:, :, None]
    )
    side = stock.reshape(len(cur), 2, 5, -1).sum(2)
    power = side / one[:, :, None]
    attack = (near[:, :, :5] * live[:, None, :5]).sum(2)
    hold = (near[:, :, 5:] * live[:, None, 5:]).sum(2)
    c = (near * kit[:, None, :, 0]).sum(2)
    site = attack + c * 2
    best = site.argmax(1)
    a = np.arange(len(cur))
    sec = (115 - z["sec"]).clip(min=0)
    x = np.c_[
        one,
        gap,
        gap / one.sum(1),
        one == 1,
        side[:, 0] - side[:, 1],
        power[:, 0, :3] - power[:, 1, :3],
        sec,
        np.exp(-sec / 20),
        c.max(1),
        c.sum(1) == 0,
        (kit[:, :, 12] == 3).any(1),
        attack[a, best],
        hold[a, best],
        site[a, best] - hold[a, best],
    ]
    ok = live[:, :, None] & live[:, None, :] & z["seen"][:, 0] & (cur[:, :, 8] > 0)[:, :, None]
    aimed = (ok * np.exp(-degrees(cur) / 8)).max(1)
    return np.c_[x, aimed[:, :5].sum(1), aimed[:, 5:].sum(1)]


def price(z, cv, q, x, y):
    out = {k: np.zeros(len(x)) for k in ("now", *q)}
    weight = {k: complete(v.reshape(-1, 2, 5, 2).sum(2)) for k, v in q.items()}
    for a, b in zip(*cv, strict=True):
        dx = ((x - x[a].mean(0)) / x[a].std(0).clip(0.04)).clip(-4, 4)
        r = np.c_[np.ones(len(x)), dx]
        out["now"][b] = expit(r[b] @ logistic(r[a], z["win"][a], penalty=125))
        fit = logistic(np.c_[r[a], 3 * y[a, :4]], z["win"][a], penalty=125)
        v = expit((r[b] @ fit[:-4])[:, None] + np.r_[3 * fit[-4:], 0])
        for key, p in weight.items():
            out[key][b] = (v * p[b]).sum(1)
    return out


def main():
    z = load()
    x = design(z)
    d = development()[0]
    frame = d.iloc[z["r"]]
    y = (z["dst"][:, None, None] == np.arange(10)[:, None]) & (z["trade"][:, None, None] == np.arange(2))
    rows = []
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        f = gather(GPU, z, s)
        p = {k: v for k, v in f.items() if not k.endswith("_edges")}
        for key, transform in [
            ("victim", complete),
            ("kill", lambda a: complete(a.sum(2))),
            ("untraded", lambda a: complete(a[:, :, 0])),
            ("trade", lambda a: a[:, :, 1].sum(1)),
        ]:
            assess(rows, z, frame, s, key, transform(y), {k: transform(v) for k, v in p.items()}, ["race"])
        w = price(z, cv, p, x, complete(y.reshape(-1, 2, 5, 2).sum(2)))
        assess(rows, z, frame, s, "win", z["win"], w, ["race", "direct"])
        if s == "strict":
            np.savez_compressed(FILE, r=z["r"], tick=z["tick"], p=p["direct"], win=w["direct"], edge=f["direct_edges"])
        print(s, ((w["direct"] - z["win"]) ** 2).mean(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "aragonitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
