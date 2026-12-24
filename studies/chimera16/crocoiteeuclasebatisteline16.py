"""Measure incremental value of ray projections over full present kinematics."""

import numpy as np
from crocoiteeuclasebatistefit16 import bob, data, folds, predict, read, store
from crocoiteeuclasebatisteturn16 import death_time, probes
from crocoiteeuclaseheddlefield16 import unit


def panel(o, t, f):
    g = read("ray", store)
    p = read("pair", store)
    z = read("turn", store)
    m = t["ally"]
    i, j, u = [t[k][m] for k in ["i", "j", "u"]]
    alive = p["live"] & (g["steps"] < death_time(o, i, u)[:, None]) & (g["steps"] < t["death"][m, None])
    flip = alive & (p["actual"] != p["same"])
    dt = np.where(flip, g["steps"], 9999).min(1)
    labels = dict(line32=dt <= 32, line64=dt <= 64, trade=z["y"][:, 4], death=z["y"][:, 5], hit=t["duel"][m] <= 64)
    now = dict(probes(o, t, f, g))["now"]
    x = o["x"].astype(float)

    def velocity(h):
        return (x[i, 64, h, 2:5] - x[i, 56, h, 2:5]) / 32

    def frame(a):
        gap = unit(x[i, 64, u, 2:5] - x[i, 64, j, 2:5])
        return np.c_[np.linalg.norm(a, axis=1), (a * gap).sum(1), a[:, 0] * gap[:, 1] - a[:, 1] * gap[:, 0]]

    base = np.c_[now, frame(velocity(j)), frame(velocity(u)), frame(velocity(j) - velocity(u))]
    opts = {"now": now, "velocity": base}
    for tag in ["personal", "shooter", "both", "wrong", "old", "back"]:
        change = (p[tag] != p["same"]).astype(float)
        opts[tag] = np.c_[base, change[:, :2].mean(1), change[:, 2:].mean(1)]
    opts["union"] = np.c_[opts["both"], opts["personal"][:, -2:], opts["shooter"][:, -2:]]
    return i, labels, dt, opts


def main():
    b, *_ = data()
    o, t, f = [read(k, bob) for k in ["data", "task", "field"]]
    i, labels, dt, opts = panel(o, t, f)
    r = o["r"][i]
    y = np.column_stack(list(labels.values()))
    out = dict(y=y, names=np.array(list(labels)), dt=dt)
    for tag, x in opts.items():
        for k, tr, te in folds(b, o["src"][i]):
            out[k + tag] = np.column_stack([predict(x, a, r, tr, te, r >= 0, 10) for a in y.T])
        print(tag, flush=True)
    np.savez(store("line"), **out)


if __name__ == "__main__":
    main()
