"""Transport Cleat's grid fit unchanged to immediate post-kill states."""

import numpy as np
from crocoiteeuclasecleatcount16 import balance, fit
from crocoiteeuclasecleatcount16 import store as cleat
from crocoiteeuclasekeelclock16 import data, folds, loom, read, store, total
from crocoiteeuclaserelaycontrol16 import enhance
from crocoiteeuclasewanereach16 import project
from scipy.special import expit


def build(live, age, x, gear, kit, path):
    def both(val):
        t = total(val)
        return np.c_[t, t[:, 0] - t[:, 1]]

    time = age / 2624
    stat = np.c_[both(live), both(x[:, :, 0] / 100), both(gear), time, time**2, kit.any(1), both(live)[:, 2] * time]
    f = dict(live=live, static=stat)
    n = dict(age=age)
    clock = project(dict(route=path, kit=kit), f, n, np.zeros_like(gear), 0)
    return np.c_[stat, enhance(n, f), clock]


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", loom)
    at = read("access", store)
    old = read("shrink", cleat)
    i = z["i"]
    from crocoiteeuclasenorthnav16 import store as north

    with np.load(north("nav")) as src0:
        gear = src0["state"][n["i"], :, 1]
    grid = build(f["live"], n["age"], n["x"][:, -1].astype(float), gear * f["live"], a["kit"], a["route"])
    print(np.abs(grid - route).max(0))
    np.testing.assert_allclose(grid, route, atol=1e-5)
    kill = build(at["live"], at["age"], z["x"][:, -1].astype(float), gear[i] * at["live"], at["kit"], at["path"])
    out = {}
    y = b["win"][src]
    for k, tr, te in folds(b, src):
        for pen in [3, 10, 60]:
            w = fit(route, y, balance(tr, n["r"]), pen)[te]
            pred = expit(w[:, 0] + (route * w[:, 1:]).sum(1))
            if pen == 3:
                np.testing.assert_allclose(pred, old[k + "3"])
            out[k + "grid" + str(pen)] = expit(w[i, 0] + (kill * w[i, 1:]).sum(1))
            v = fit(kill, y[i], tr[:, i], pen)[te[i]]
            out[k + "local" + str(pen)] = expit(v[:, 0] + (kill * v[:, 1:]).sum(1))
    np.savez(store("route"), **out)


if __name__ == "__main__":
    main()
