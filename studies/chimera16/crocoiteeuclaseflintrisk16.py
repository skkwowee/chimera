"""Pool directional map probes into incoming threats per living player."""

import numpy as np
from crocoiteeuclasecleatcount16 import folds, predict, relay, wane
from crocoiteeuclaseflintpose16 import data, read, store
from crocoiteeuclasewanerisk16 import joint, options


def probes(p, s, r, n):
    i, j, h = p["i"], p["j"], p["h"]
    live = r["wall0"][i, j, h] & ~p["smoke"]
    angle = np.exp(-r["angle0"][i, j, h] / 15)
    reverse = np.exp(-r["angle0"][i, h, j] / 15)
    active = angle * (1 - r["flash0"][i, j] / 2).clip(0, 1)
    state = np.exp(-p["kin"][:, -1])

    def pool(*args):
        z = np.zeros((len(n["r"]), 10, len(args)))
        np.maximum.at(z, (i, h), np.column_stack(args))
        return z[s["i"], s["v"]]

    ctrl = pool(active * state, active * reverse, state * reverse, active * p["kin"][:, 0], active * p["kin"][:, 4])
    yield "motion", ctrl
    for tag in ["both", "back", "lag", "swap", "actor", "enemy", "room"]:
        openpath = (p["plus"] | p["minus"]) if tag == "room" else p[tag]
        soon = ~live * (~p["smoke"]) * openpath.any(1)
        risk = soon * active
        block = pool(risk, risk * reverse, risk * state, risk * openpath[:, :2].any(1), soon * state)
        yield tag, np.c_[ctrl, block]


def main():
    b, d, src, n, f, a, count, route = data()
    s = read("slot", wane)
    x = options(s)["history"]
    i, v = s["i"], s["v"]
    p = read("probe", store)
    r = read("ray", relay)
    out = {}
    for tag, z in probes(p, s, r, n):
        for k, tr, te in folds(b, src):
            q = predict(np.c_[x, z], s["delay"] <= 128, tr[:, i], te[i], 300)
            pred = np.zeros_like(f["live"], float)
            pred[i, v] = q
            out[k + tag] = pred
            out[k + tag + "law"] = joint(pred)
        print(tag)
    np.savez(store("risk"), **out)


if __name__ == "__main__":
    main()
