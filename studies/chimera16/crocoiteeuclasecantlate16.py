"""At +8, compare current victim readiness against impact-time geometry and preimpact motion."""

import numpy as np
from crocoiteeuclasecanthistory16 import data, flint, read, store
from crocoiteeuclaseflintrace16 import folds, inputs, predict
from crocoiteeuclaserelaypair16 import axis, project
from crocoiteeuclasevaneleave16 import frozen


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("land", store)
    sel = z["sel"]
    s = read("anchor", flint)
    q = read("reply", flint)
    u = q["u"][sel]
    e = read("events", flint)
    cad = read("cadence", store)
    i, j, h = z["i"], z["j"], z["h"]
    row = np.arange(len(i))
    x = z["x"].astype(float)
    gaze = axis(x[row, :, h])
    initial = frozen(x[:, 1], row, h, j)
    old = frozen(x[:, 0], row, h, j)

    def change(t, bearing):
        return (project(gaze[:, t], bearing) - project(gaze[:, t + 1], bearing)).clip(-45, 45) / 45

    pre = change(0, old)
    now = change(1, initial)
    moved = project(gaze[:, 1], gaze[:, 2])
    after = cad["shot"][sel] <= 8
    cold = (cad["age"][sel] > 16) & (e["reverse"][u] > s["dt"][sel]) & ~after
    win = q["win"][sel]
    returned = q["returned"][sel]
    death = q["killed"][sel]
    out = dict(cold=cold, after=after, win=win, returned=returned, death=death, pre=pre, now=now, moved=moved)
    base = inputs(z, n)
    ctrl = np.c_[cad["burst"][sel], cad["age"][sel] <= 8, after]
    designs = dict(
        plain=base["base"],
        impact=base["lag"],
        wrong=base["swap"],
        view=base["view"],
        team=base["team"],
        turn=np.c_[base["lag"], pre, now, moved.clip(0, 45) / 45],
        path=np.c_[base["view"], pre, now, moved.clip(0, 45) / 45],
    )
    for name, features in designs.items():
        for k, tr, te in folds(b, src):
            for tag, y in [("win", win), ("reply", returned), ("dead", death)]:
                out[k + name + tag] = predict(np.c_[features, ctrl], y, tr[:, i], te[i], 40)
    print(len(i), after.sum(), cold.sum(), returned[cold].sum())
    np.savez(store("late"), **out)


if __name__ == "__main__":
    main()
