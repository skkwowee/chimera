"""Price one-second reply and death branches at impact, never at the prior read."""

import numpy as np
from crocoiteeuclasecleatcount16 import fit, folds, predict
from crocoiteeuclaseflintpose16 import data, read, store
from crocoiteeuclaselumenfield16 import rotate
from scipy.special import expit


def inputs(z, n):
    x = z["x"]
    i, j, h = z["i"], z["j"], z["h"]
    m = np.arange(len(i))
    pos = x[:, -1, :, 2:5]
    live = x[:, -1, :, 0] > 0
    side = h // 5

    def both(value):
        total = value.reshape(-1, 2, 5).sum(2)
        return np.c_[total[m, side], total[m, 1 - side]]

    hp = x[:, -1, :, 0] / 100
    gap = np.linalg.norm(pos - n["bomb"][i, None], axis=2)
    reach = np.exp(-gap / 900) * live
    dist = np.linalg.norm(pos[m, j] - pos[m, h], axis=1)
    time = (n["age"][i] + z["dt"]) / 2624
    base = np.c_[
        side,
        both(live),
        both(hp),
        both(reach),
        time,
        side * time,
        dist / 1200,
        hp[m, j],
        hp[m, h],
        np.exp(-dist / 500),
        z["cues"][m, h],
        both(z["cues"][:, :, 0]),
    ]
    alt = rotate(live)

    def readiness(lag, other):
        k = str(lag)
        w = alt[m, h] if other else h
        angle = z["angle" + k][m, w, j]
        visible = z["wall" + k][m, h, j] & ~z["smoke" + k][m, h, j]
        flash = z["flash" + k][m, w]
        focus = np.exp(-angle / 12)
        return np.c_[angle / 90, focus, visible, flash, focus * visible * (1 - flash / 2).clip(0, 1)]

    def support(who, target):
        off = (np.arange(10) // 5 == who[:, None] // 5) & (np.arange(10) != who[:, None]) & live
        v = z["wall0"][m, :, target] & ~z["smoke0"][m, :, target] & off
        aim = np.exp(-z["angle0"][m, :, target] / 12)
        return np.c_[v.any(1), (aim * v).max(1), (aim * off).max(1)]

    full = readiness(0, False)
    return dict(
        base=base,
        view=np.c_[base, full],
        swap=np.c_[base, readiness(0, True)],
        lag=np.c_[base, readiness(16, False)],
        team=np.c_[base, full, support(h, j), support(j, h)],
    )


def main():
    b, d, src, n, f, a, count, route = data()
    q = read("reply", store)
    z = read("anchor", store)
    i = z["i"]
    y = q["win"]
    rep = q["returned"]
    dead = q["killed"]
    assert not (rep & dead).any()
    out = {}
    for tag, x in inputs(z, n).items():
        for k, train, test in folds(b, src):
            tr = train[:, i]
            te = test[i]
            u = predict(x, rep, tr, te, 40)
            v = (1 - u) * predict(x, dead, tr & ~rep, te, 40)
            law = np.c_[1 - u - v, u, v]
            w = fit(np.c_[x, rep, dead], y, tr, 40)[te]
            off = w[:, 0] + (x * w[:, 1:-2]).sum(1)
            value = expit(off[:, None] + w[:, -2:] @ np.array([[0, 1, 0], [0, 0, 1]]))
            out[k + tag + "price"] = value
            out[k + tag + "law"] = law
            out[k + tag + "direct"] = predict(x, y, tr, te, 40)
        print(tag)
    np.savez(store("race"), **out)


if __name__ == "__main__":
    main()
