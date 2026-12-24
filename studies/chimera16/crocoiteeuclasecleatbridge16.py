"""Price future turns toward a single candidate per player and all ensuing damage in training only."""

import numpy as np
from crocoiteeuclasecleatcount16 import balance, data, fit, folds, read, relay, store
from scipy.special import expit


def pick(n, p, ix, mode):
    i, j = p["i"][ix], p["j"][ix]
    rank = p["dist"][ix]
    if mode == "source":
        rank = rank - 1600 * (p["fire"][ix] | p["step"][ix])
    key = i * 10 + j
    order = np.lexsort((p["h"][ix], rank, key))
    return order[np.unique(key[order], return_index=True)[1]]


def main():
    b, d, src, n, f, a, count, route = data()
    p = read("pair", relay)
    resp = read("response", store)
    ix = resp["ix"]
    y = b["win"][src]
    out = {}
    for mode in ["near", "source"]:
        take = pick(n, p, ix, mode)
        sel = ix[take]
        i, j = p["i"][sel], p["j"][sel]
        side = j // 5

        def team(v, i=i, side=side):
            return np.bincount(i * 2 + side, weights=v, minlength=len(y) * 2).reshape(-1, 2)

        cover = p["covered"][sel]
        active = p["step"][sel] | p["fire"][sel]
        x = np.c_[
            route,
            team(np.ones(len(i))),
            team(active),
            team(cover),
            team(p["dist"][sel] / 1500),
            team(p["basic"][sel, 2]),
        ]
        for task, h in [("turn", 64), ("hit", 128)]:
            event = p[task][sel] <= h

            def block(v, team=team, cover=cover, active=active):
                return np.c_[team(v), team(v * cover), team(v * active)]

            actual = block(event)
            for k, tr, te in folds(b, src):
                w = fit(np.c_[x, actual], y, balance(tr, n["r"]), 100)[te]
                off = w[:, 0] + (w[:, 1:-6] * x).sum(1)
                for tag in ["real", "wrong", "base"]:
                    values = block(resp[k + tag + task][take])
                    out[k + mode + task + tag] = expit(off + (w[:, -6:] * values).sum(1))
        print(mode, len(take))
    np.savez(store("bridge"), **out)


if __name__ == "__main__":
    main()
