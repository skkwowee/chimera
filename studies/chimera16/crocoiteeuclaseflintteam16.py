"""Does impending exposure improve aggregate casualty forecasts beyond live threats?"""

import numpy as np
from crocoiteeuclaseflintpose16 import data, read, store
from crocoiteeuclasewanelaw16 import designs, folds, law, losses, relay


def summary(p, r, n):
    i, j, h = p["i"], p["j"], p["h"]
    hidden = ~r["wall0"][i, j, h] & ~p["smoke"]
    a = np.exp(-r["angle0"][i, j, h] / 15) * (1 - r["flash0"][i, j] / 2).clip(0, 1)
    u = np.exp(-r["angle0"][i, h, j] / 15) * (1 - r["flash0"][i, h] / 2).clip(0, 1)

    def pool(x):
        z = np.zeros((len(n["r"]), 10))
        np.maximum.at(z, (i, h), x)
        z = z.reshape(-1, 2, 5)
        return np.c_[z.max(2), z.sum(2)]

    base = pool(hidden * a)
    yield "motion", np.c_[base, pool(hidden * a * p["kin"][:, 8])]
    for tag in ["both", "room", "swap", "actor"]:
        opened = p["plus"] | p["minus"] if tag == "room" else p[tag]
        soon = hidden * (opened * np.array([1, 0.9, 0.7, 0.5, 0.3])).max(1)
        yield tag, np.c_[base, pool(soon * a), pool(soon * a * (1 - u))]


def main():
    b, d, src, n, f, a, count, route = data()
    p = read("probe", store)
    r = read("ray", relay)
    x = dict(designs(read("pair", relay), n, f))["cue"]
    obs = losses(f, 128)
    out = {}
    for tag, z in summary(p, r, n):
        for k, tr, te in folds(b, src):
            out[k + tag] = law(np.c_[x, z], count, obs, tr, te)
        print(tag)
    np.savez(store("team"), **out)


if __name__ == "__main__":
    main()
