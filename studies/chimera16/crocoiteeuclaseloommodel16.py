"""Does aim at the killer identify a responder beyond distance, path and readiness?"""

import numpy as np
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclaseflintpose16 import read
from crocoiteeuclaseloomlabel16 import data, store
from crocoiteeuclaserelayweight16 import predict


def options(z, p, m, n):
    u, j, g, h, i = [p[k] for k in ("u", "j", "g", "h", "i")]
    x = z["x"][:, -1]
    live = x[:, :, 0] > 0
    side = g // 5
    row = np.arange(len(g))

    def both(value):
        t = value.reshape(-1, 2, 5).sum(2)[u]
        return np.c_[t[row, side], t[row, 1 - side]]

    hp = x[:, :, 0] / 100
    reach = np.exp(-np.linalg.norm(x[:, :, 2:5] - n["bomb"][z["i"], None], axis=2) / 900) * live
    time = (n["age"][i] + z["dt"][u]) / 2624
    base = np.c_[
        side, both(live), both(hp), both(reach), time, time * side, hp[u, g], hp[u, j], reach[u, g], reach[u, j]
    ]

    def scale(t):
        return np.c_[t / 1000, np.exp(-t / 400)]

    gap = np.c_[base, scale(p["dist"]), scale(p["spacing"]), p["width"] / 90, np.exp(-p["width"] / 15)]
    clear = z["wall0"][u, g, j] & ~z["smoke0"][u, g, j]
    ready = clear * (1 - z["flash0"][u, g] / 2).clip(0, 1)
    threat = np.exp(-z["angle0"][u, j, g] / 15)
    path = np.c_[
        gap,
        clear,
        p["clear"],
        p["before"],
        z["smoke0"][u, g, j],
        z["flash0"][u, g],
        z["flash0"][u, j],
        ready * threat,
        threat,
    ]
    for tag in ["one", "eight"]:
        path = np.c_[path, m[tag + "speed"], m[tag].astype(float)]
    yield "gap", gap
    yield "path", path

    def focus(angle):
        f = np.exp(-angle / 15)
        return np.c_[angle / 90, f, ready * f, f * m["one"][:, :3].any(1)]

    aim, old, mid, turn = p["aim"].T
    now = np.c_[path, focus(aim)]
    yield "aim", now
    yield "wrong", np.c_[path, focus(p["fake"][:, 0])]
    yield "stale", np.c_[path, focus(old)]
    change = (old - aim).clip(-45, 45) / 45
    arc = np.c_[now, change, (mid - aim).clip(-45, 45) / 45, turn.clip(0, 90) / 90, focus(old)]
    yield "arc", arc
    yield "cue", np.c_[now, p["own"], p["foe"]]
    yield "rotate", np.c_[now, p["other"], p["foe"]]
    yield "current", np.c_[path, focus(z["angle0"][u, g, j])]


def tasks(p):
    return dict(
        damage=p["hurt"] <= 64,
        trade=p["trade"] <= 128,
        clean=(p["trade"] <= 128) & (p["trade"] < p["repeat"][p["u"]]),
        loss=p["loss"] <= 128,
    )


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", store)
    p = read("pair", store)
    m = read("probe", store)
    i = p["i"]
    out = {}
    for tag, x in options(z, p, m, n):
        for k, tr, te in folds(b, src):
            for task, y in tasks(p).items():
                out[k + tag + task] = predict(x, y, tr[:, i], te[i], 65)
        print(tag)
    np.savez(store("model"), **out)


if __name__ == "__main__":
    main()
