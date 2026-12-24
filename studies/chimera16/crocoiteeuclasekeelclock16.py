"""Absolute T/CT orientation, travel margins and removal of the best live CT."""

import numpy as np
from crocoiteeuclasekeelaccess16 import data, loom, read, store
from crocoiteeuclaseloomvalue16 import folds, predict
from crocoiteeuclaselumenfield16 import rotate


def margins(a, tag="route"):
    live = a["live"]
    kit = a["kit"]
    time = 41 - a["age"] / 64
    if tag == "short":
        time = time - 1
    if tag == "stale":
        time = time + 4
    if tag == "wrong":
        kit = np.take_along_axis(kit, rotate(live), axis=1)
    if tag == "none":
        kit = np.zeros_like(kit)
    length = a["line" if tag == "line" else "path"][:, -1]
    need = np.where(kit, 5.0, 10.0)
    travel = (length - 60).clip(0) / 230
    if tag == "static":
        travel = np.zeros_like(travel)
    cost = np.where(a["active"], need - a["progress"] / 64, need + travel)
    return np.where(live & (np.arange(10) >= 5), time[:, None] - cost, -90.0)


def impact(m):
    best = m.max(1)
    others = np.where(np.eye(10, dtype=bool), -90.0, m[:, None, :]).max(2)
    lost = best[:, None].clip(-5, 10) - others.clip(-5, 10)
    return np.c_[best.clip(-8, 10) / 10, best < 0, (np.sort(m, axis=1)[:, -2]).clip(-8, 10) / 10], lost / 15


def total(x):
    return x.reshape(-1, 2, 5).sum(2)


def designs(a, z):
    live = a["live"]
    hp = z["x"][:, -1, :, 0] / 100
    kit = a["kit"]
    time = a["age"] / 2624
    count = total(live)
    diff = count[:, 0] - count[:, 1]
    base = np.c_[count, total(hp), time, time**2, time * diff, z["h"] // 5]
    yield "base", base
    reach = live * np.exp(-a["path"][:, -1] / 900)
    core = np.c_[
        base, total(reach), reach.reshape(-1, 2, 5).max(2), kit.any(1), a["active"].any(1), total(a["equipment"])
    ]
    yield "core", core
    for tag in ["route", "line", "wrong", "none", "static", "short", "stale"]:
        m = margins(a, tag)
        block, _ = impact(m)
        yield tag, np.c_[core, block]
    block, lost = impact(margins(a))
    j = z["j"]
    row = np.arange(len(j))
    yield "holder", np.c_[core, block, lost[row, j], (lost * hp).sum(1), (lost * kit).sum(1)]


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", loom)
    a = read("access", store)
    i = z["i"]
    y = b["win"][src[i]]
    v = read("value", loom)
    side = z["h"] // 5
    np.testing.assert_array_equal(y, np.where(side == 0, v["win"], 1 - v["win"]))
    out = dict(y=y, margin=margins(a))
    for name, x in designs(a, z):
        for k, tr, te in folds(b, src):
            for pen in [8, 35, 100]:
                out[k + name + str(pen)] = predict(x, y, tr[:, i], te[i], pen)
            out[k + "loom"] = np.where(side == 0, v[k + "gapwin"], 1 - v[k + "gapwin"])
        print(name)
    np.savez(store("clock"), **out)


if __name__ == "__main__":
    main()
