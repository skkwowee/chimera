"""Recover the ordered pair mass by time and the aggregate conditional return forecast."""

import numpy as np
from crocoiteeuclasehankdistill16 import data, filament, folds, read
from crocoiteeuclasetwillstate16 import ply, store


def main():
    b, d, src, *_ = data()
    c = read("clock", store)
    q = read("reply", store)
    m = read("mass", store)
    h = read("late", ply)
    side = read("side", ply)
    idx = read("convert", filament)
    f, g = idx["forward"], idx["reverse"]
    out = {}
    for when, pair in [("short", read("short", store)), ("long", read("allocate", ply))]:
        i = pair["i"]
        first = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
        for k, _, _ in folds(b, src):
            inc = h[k + "focusfast"] * c[k + "gun"] if when == "short" else h[k + "focuschain"]
            t = side[k + "duelside"]
            prob = pair[k + "route"]
            convert = q[k + "team" + when + "side"]
            total = np.zeros(len(f) * 2)
            for ix, p, goal in [(f, prob * convert, t), (g, prob * (1 - convert), 1 - t)]:
                total[ix] = p * (inc * goal / np.add.reduceat(p, first))[i]
            offset = 1 if when == "short" else 5
            for j, ix in enumerate([f, g]):
                reply = np.add.reduceat((total * q[k + "team" + when + "return"])[ix], first)
                np.testing.assert_allclose(reply, m[k + "raceteam"][:, offset + 2 * j + 1], atol=1e-6)
            out[k + when] = total
    np.savez(store("order"), **out)


if __name__ == "__main__":
    main()
