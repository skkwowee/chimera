"""Compose conditional probabilities over both possible times and every live pair."""

import numpy as np
from crocoiteeuclaseweavechoice16 import distribution, features
from crocoiteeuclaseweaveprice16 import code, heddle, target
from crocoiteeuclaseweavereply16 import data, folds, read, response, store
from crocoiteeuclaseweavereply16 import features as incoming


def combine(h, g, p, ret):
    n = int(h["size"])
    m = len(p)
    i = h["i"][:m]
    ct = np.maximum(h["u"][:m], h["v"][:m])
    base = code(h["v"][:m] >= 5, False, g["j"][i] == ct, False)
    idx = i[:, None] * 17 + base[:, None] + [4, 0]

    def group(x, w):
        return np.bincount(x.ravel(), weights=w.ravel(), minlength=n * 17).reshape(n, 17)

    mass = group(idx, p * (1 - ret)) + group(idx + 1, p * ret)
    mass[:, 0] = 1 - mass.sum(1)
    assert mass.min() >= -1e-10
    return mass


def main():
    b, *_ = data()
    h = read("data", store)
    z = read("features", store)
    g = read("grid", heddle)
    q = read("choice", store)
    race = read("race", store)
    reply = read("reply", store)
    n = int(h["size"])
    m = np.searchsorted(h["i"], n)
    i = h["i"][:m]
    start = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    out = {}
    for clock in ["rolling", "fixed"]:
        label = target(h, g, clock)[:n]
        truth = combine(
            h,
            g,
            z["yes"][:m, None] * (np.arange(2) == (h["dt"][i, None] > 64)),
            ((label[i, None] > 0) & (label[i, None] % 2 == 0)),
        )
        np.testing.assert_array_equal(truth, np.eye(17)[label])
        out[clock] = label
    for k, _, te in folds(b, h["src"]):

        def mass(tag, incidence, k=k, te=te):
            first = race[k + incidence + "first"]
            early = race[k + incidence + "early"]
            p = distribution(h, features(z, tag), q[k + tag], te)
            return p * np.c_[first * early, first * (1 - early)][i]

        current = mass("now", "now")
        for clock in ["rolling", "fixed"]:
            for tag in ["base", "pair", "help", "before", "fake", "sound", "other"]:
                ret = response(h, z, incoming(z, tag), reply[k + tag + clock], te)
                out[k + clock + tag] = combine(h, g, current, ret)
                out[k + clock + tag + "conditional"] = np.add.reduceat(ret * z["yes"][:m, None], start, axis=0)
                if tag == "help":
                    out[k + clock + "pairmass"] = current
                    out[k + clock + "joint"] = current * ret
                    for choice, incidence, name in [
                        ("base", "base", "plain"),
                        ("base", "now", "role"),
                        ("now", "base", "timing"),
                        ("wrong", "wrong", "wrong"),
                        ("old", "old", "old"),
                        ("sound", "sound", "reports"),
                    ]:
                        out[k + clock + name] = combine(h, g, mass(choice, incidence), ret)
            print(k, clock, flush=True)
    np.savez(store("law"), **out)


if __name__ == "__main__":
    main()
