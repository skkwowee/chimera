"""Re-anchor before either player dies and before the teammate damages the killer."""

import numpy as np
from crocoiteeuclaseloommodel16 import data, folds, options, predict, read, store
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclaserelaypair16 import axis, project


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", store)
    p = read("pair", store)
    m = read("probe", store)
    l = read("after", store)
    start = dict(options(z, p, m, n))["aim"]
    out = {}
    for lag in [16, 32]:
        t = str(lag)
        u, j, g, i = [p[k] for k in ["u", "j", "g", "i"]]
        x = l["x"][:, lag]
        live = x[:, :, 0] > 0
        idx = np.flatnonzero(l["valid"][u, lag] & live[u, g] & live[u, j] & (p["hurt"] > lag) & (p["repeat"][u] > lag))
        out[t + "idx"] = idx
        u, j, g, i = u[idx], j[idx], g[idx], i[idx]
        other = rotate(live)[u, g]

        def readiness(who, t=t, u=u, j=j, g=g):
            clear = l["wall" + t][u, g, j] & ~l["smoke" + t][u, g, j]
            angle = l["angle" + t][u, who, j]
            flash = l["flash" + t][u, who]
            focus = np.exp(-angle / 15)
            return np.c_[angle / 90, focus, flash, clear, clear * focus * (1 - flash / 2).clip(0, 1)]

        def turn(who, u=u, lag=lag, j=j):
            hist = l["x"][u, : lag + 1, who].astype(float)
            gaze = axis(hist)
            ray = l["x"][u, 0, j, 2:5] - hist[:, 0, 2:5]
            ray[:, 2] += -19 - 14 * l["x"][u, 0, j, 7] + 18 * hist[:, 0, 7]
            error = project(gaze, ray[:, None] / np.linalg.norm(ray, axis=1).clip(1)[:, None, None])
            moved = project(gaze[:, 0], gaze[:, -1])
            return np.c_[
                (error[:, 0] - error[:, -1]).clip(-60, 60) / 60,
                moved.clip(0, 90) / 90,
                (error.min(1) <= 10) & (moved >= 10),
            ]

        signals = l["c"][:, 1 : lag + 1].any(1)
        ctrl = np.c_[
            start[idx],
            x[u, g, 0] / 100,
            x[u, j, 0] / 100,
            np.linalg.norm(x[u, g, 2:5] - x[u, j, 2:5], axis=1) / 1000,
            l["angle" + t][u, j, g] / 90,
            signals[u, g],
            signals[u, j],
        ]
        now = readiness(g)
        tasks = dict(trade=(p["trade"][idx] <= 128) & (p["trade"][idx] < p["repeat"][u]), damage=p["hurt"][idx] <= 64)
        out[t + "multi"] = g != other
        out[t + "quiet"] = ~signals[u, g, 0]
        print(t, len(i), len(np.unique(n["r"][i])), tasks["trade"].sum(), tasks["damage"].sum())
        for tag, val in dict(
            start=ctrl,
            now=np.c_[ctrl, now],
            wrong=np.c_[ctrl, readiness(other)],
            turn=np.c_[ctrl, turn(g)],
            both=np.c_[ctrl, now, turn(g)],
            rotate=np.c_[ctrl, turn(other)],
        ).items():
            for k, tr, te in folds(b, src):
                for name, y in tasks.items():
                    out[t + name] = y
                    out[t + k + tag + name] = predict(val, y, tr[:, i], te[i], 70)
    np.savez(store("later"), **out)


if __name__ == "__main__":
    main()
