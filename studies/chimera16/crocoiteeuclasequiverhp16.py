"""Compare stale, current health and fresh gun information on the Pivot cohorts."""

import numpy as np
from crocoiteeuclasenorthnet16 import SPLITS, regress
from crocoiteeuclasepivotevent16 import store as pivot
from crocoiteeuclasequiverland16 import north, panel, store


def inputs(a, n):
    i = a["i"]
    t = a["now"]
    k = np.arange(len(i))
    g, v = a["g"], a["v"]
    hp = a["pose"][:, -1, :, 0].astype(float) / 100
    live = hp > 0

    def total(x):
        return x.reshape(-1, 2, 5).sum(2)

    side = g // 5
    dmg = a["damage"] / 100
    true = a["delta"] / 100
    pre = n["state"][i, :, :2].reshape(-1, 2, 5, 2).sum(2).reshape(-1, 4)
    gear = total(n["state"][i, :, 1] * live)
    stale = np.c_[total(n["live"][i]), pre, t / 1280]
    hit = np.c_[side, dmg, (side * 2 - 1) * dmg]
    now = np.c_[total(live), total(hp), gear, t / 1280]
    before = hp.copy()
    before[k, v] += true
    exact = np.c_[side, true, (side * 2 - 1) * true]
    signed = side * 2 - 1
    yield "stale", stale
    yield "pivot", np.c_[stale, hit]
    yield "roster", np.c_[total(live), gear, t / 1280]
    yield "hp", now
    yield "side", np.c_[now, side]
    yield "damage", np.c_[now, true, signed * true]
    yield "exact", np.c_[now, exact]
    yield "amount", np.c_[now, hit]
    yield "named", np.c_[now, exact, hp[k, v] * signed, hp[k, g] * signed]
    yield "hpOnly", np.c_[total(live), total(hp), t / 1280]
    if np.all(a["lag"] == 0):
        yield "before", np.c_[total(live), total(before), gear, t / 1280]


def main():
    b, z, d, q, base, keep, site, plant = panel()
    out = {}
    with np.load(store("land")) as data, np.load(north("nav")) as n, np.load(pivot("answer")) as old:
        for lag in (0, 16, 32):
            idx = np.flatnonzero((data["lag"] == lag) & data["first"])
            a = {k: data[k][idx] for k in data}
            i = a["i"]
            perm = np.argsort(old[str(lag)])[np.argsort(np.argsort(i))]
            np.testing.assert_array_equal(i, old[str(lag)][perm])
            y = b["win"][q[i]]
            print(lag, len(i), np.unique(a["delta"] - a["damage"], return_counts=True))
            designs = dict(inputs(a, n))
            for split in SPLITS:
                tr = b[split + "_tr"][:, q[i]]
                te = b[split + "_te"][:, q[i]].argmax(0)
                k = split + str(lag) + "_"
                for tag, x in designs.items():
                    out[k + tag] = regress(tr, te, x, y, 30)
                np.testing.assert_allclose(out[k + "pivot"], old[split + str(lag)][perm, 1], atol=1e-7)
    np.savez(store("hp"), **out)


if __name__ == "__main__":
    main()
