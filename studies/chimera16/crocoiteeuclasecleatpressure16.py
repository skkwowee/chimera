"""Compact postplant race interactions. Can proximity and time change the price of a body?"""

import numpy as np
from crocoiteeuclasecleatcount16 import balance, data, folds, predict, store
from crocoiteeuclaselumenfield16 import rotate


def designs(route, n, f, a, count):
    ct = f["live"][:, 5:]
    live = f["live"]
    t, c = count.T
    idx = np.arange(len(live))[:, None]
    alt = rotate(live)

    def block(path, kit):
        reach = np.exp(-path / 700) * live
        margin = 41 - n["age"][:, None] / 64 - (path[:, 5:] - 60).clip(0) / 230 - np.where(kit[:, 5:], 5, 10)
        need = np.where(ct, margin, -99).max(1)
        # A retake needs room to contest the site before a defuse starts.
        time = (need / 10).clip(0, 1)
        delay = (need / 20).clip(0, 1)
        hold = reach[:, :5].max(1)
        entry = reach[:, 5:].max(1)
        free = (1 - hold) * entry
        return np.c_[
            time,
            delay,
            (need < 2),
            time * np.log(c / t),
            time * (c == 1),
            time * (t == 1),
            free,
            time * free,
            hold * entry,
            hold * (1 - time),
            time * route[:, 5],
        ]

    main = block(a["route"][:, 1], a["kit"])
    yield "low", route, 30
    yield "high", route, 300
    yield "clock", np.c_[route, main[:, :6]], 100
    yield "contact", np.c_[route, main], 100
    yield "old", np.c_[route, block(a["route"][:, 0], a["kit"])], 100
    yield "straight", np.c_[route, block(a["line"][:, 1], a["kit"])], 100
    yield "rotate", np.c_[route, block(a["route"][:, 1], a["kit"][idx, alt])], 100
    yield "contactLow", np.c_[route, main], 30
    yield "contactHigh", np.c_[route, main], 300


def main():
    b, d, src, n, f, a, count, route = data()
    out = {}
    for tag, x, pen in designs(route, n, f, a, count):
        for k, tr, te in folds(b, src):
            out[k + tag] = predict(x, b["win"][src], balance(tr, n["r"]), te, pen)
        print(tag)
    np.savez(store("pressure"), **out)


if __name__ == "__main__":
    main()
