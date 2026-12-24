"""Separate contact probability from which member of a candidate pair dies next."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclasekeelclock16 import data, folds, impact, loom, margins, predict, read, store
from crocoiteeuclaseloommodel16 import options
from scipy.special import expit


def designs(z, p, m, n, a):
    x = dict(options(z, p, m, n))
    u, g, j = p["u"], p["g"], p["j"]
    for tag in ["gap", "path", "aim", "stale", "wrong", "arc", "cue"]:
        yield tag, x[tag]
    block, lost = impact(margins(a))
    yield "clock", np.c_[x["aim"], block[u], lost[u, g], lost[u, j], a["kit"][u, g], a["kit"][u, j]]

    def advantage(who):
        hp = z["x"][:, -1, :, 0] / 100
        clear = z["wall0"][u, g, j] & ~z["smoke0"][u, g, j]

        def looks(f, t):
            return np.exp(-z["angle0"][u, f, t] / 10) * (1 - z["flash0"][u, f] / 2).clip(0, 1)

        us = looks(who, j)
        them = looks(j, who)
        diff = us - them
        edge = hp[u, who] - hp[u, j]
        return np.c_[
            edge,
            diff,
            diff * clear,
            us * them,
            edge * clear,
            diff * m["one"][:, :3].any(1),
            us * (1 - hp[u, j]),
            them * (1 - hp[u, who]),
        ]

    yield "edge", np.c_[x["aim"], advantage(g)]
    yield "fake", np.c_[x["aim"], advantage(p["wrong"])]


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", loom)
    p = read("pair", loom)
    m = read("probe", loom)
    a = read("access", store)
    q = read("next", store)
    i = p["i"]
    involved = q["win"] | q["lose"]
    out = {}
    for tag, x in designs(z, p, m, n, a):
        for k, tr, te in folds(b, src):
            mask = tr[:, i]
            fold = te[i]
            key = k + tag
            for task in ["win", "lose"]:
                out[key + task] = predict(x, q[task], mask, fold, 65)
            out[key + "in"] = predict(x, involved, mask, fold, 65)
            out[key + "given"] = predict(x, q["win"], mask & involved, fold, 65)
            if tag not in ("aim", "edge"):
                continue
            first = predict(x, q["resolved"], mask, fold, 65)
            second = predict(x, q["lost"], mask & ~q["resolved"], fold, 65) * (1 - first)
            for task in ["win", "lose"]:
                w = fit(np.c_[x, q["resolved"], q["lost"]], q[task], mask, 65)[fold]
                off = w[:, 0] + (x * w[:, 1:-2]).sum(1)
                val = expit(off[:, None] + w[:, -2:] @ np.array([[0, 1, 0], [0, 0, 1]]))
                out[key + "mix" + task] = (np.c_[1 - first - second, first, second] * val).sum(1)
        print(tag)
    np.savez(store("duel"), **out)


if __name__ == "__main__":
    main()
