"""Distinguish actor motion, team proximity and assignment of another crosshair."""

import numpy as np
from crocoiteeuclasecleatcount16 import folds, predict
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasevanesector16 import data, read, relay, store


def options(n, f, s, a, count):
    r = read("ray", relay)
    x = n["x"].astype(float)
    pos = x[:, -1, :, 2:5]
    i, j, h = s["i"], s["j"], s["h"]
    m = s["mate"]
    row = i[:, None]
    target = h[:, None]
    alt = rotate(f["live"])[i, h]
    friend = s["friend"]

    def best(v):
        return (v * friend).max(1)

    def near(u, v):
        return np.exp(-np.linalg.norm(pos[row, u] - pos[row, v], axis=2) / 800)

    def pace(u):
        return np.linalg.norm(pos[row, u] - x[row, -2, u, 2:5], axis=2).clip(0, 40) / 32

    def focus(tag):
        return np.exp(-r["angle" + tag] / 15)

    aim = focus("0")
    past = focus("32")
    old = focus("16")
    sight = r["wall0"] & ~r["smoke0"]
    reports = n["cue"].any(1)
    selfstate = np.c_[
        j < 5,
        count[i],
        n["age"][i] / 2624,
        x[i, -1, j, 0] / 100,
        x[i, -1, h, 0] / 100,
        a["route"][i, 1, j] / 1500,
        near(j[:, None], target),
        pace(j[:, None]),
        pace(target),
        s["visible"],
        r["smoke0"][i, j, h],
        r["flash0"][i, j],
        r["flash0"][i, h],
        aim[i, j, h],
        old[i, j, h],
        past[i, j, h],
        aim[i, h, j],
        reports[i, j],
        reports[i, h],
    ]
    team = np.c_[
        selfstate,
        best(near(m, target)),
        best(near(m, j[:, None])),
        best(pace(m)),
        best(sight[row, m, target]),
        best(reports[row, m, 0]),
        best(reports[row, m, 1]),
    ]

    def align(u, q):
        z = u[row, m, q]
        return np.c_[
            best(z),
            best(z * near(m, target)),
            best(z * sight[row, m, target]),
            (z * friend).sum(1),
            best(z >= np.exp(-1)),
        ]

    current = np.c_[team, align(aim, target)]
    full = np.c_[
        current, align(old, target), best((aim[row, m, target] - old[row, m, target]).clip(0)), s["cue"].any(1)
    ]
    return dict(
        actor=selfstate,
        team=team,
        current=current,
        stale=np.c_[team, align(past, target)],
        wrong=np.c_[team, align(aim, alt[:, None])],
        full=full,
    )


def main():
    b, d, src, n, f, a, count, route = data()
    s = read("leave", store)
    i = s["i"]
    out = {}
    for name, x in options(n, f, s, a, count).items():
        for k, tr, te in folds(b, src):
            for label, y in dict(gap=s["gap"], fresh=s["fresh"], depart=s["leave"] <= 64, harm=s["hit"] <= 128).items():
                if label in ("harm", "depart") and name in ("actor", "stale", "wrong"):
                    continue
                out[k + name + label] = predict(x, y, tr[:, i], te[i], 200)
        print(name)
    np.savez(store("guard"), **out)


if __name__ == "__main__":
    main()
