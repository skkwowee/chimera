"""Hold the side and return value function fixed across both duel directions."""

import numpy as np
from crocoiteeuclasecalicoblend16 import add, data, folds, grid, mixture, pop, read, store, weave
from crocoiteeuclasecalicofight16 import pairs
from crocoiteeuclasehingeduel16 import expit, fit


def main():
    b, d, src, *_ = data()
    bank = grid()
    a = read("data", weave)
    f = read("field", pop)
    anchor = read("value", pop)
    fight = read("fight", store)
    e, rev, yes, y = pairs(a)
    i, v = a["i"], a["v"]
    sign = np.where(v < 5, 1, -1)
    event = np.where(a["yes"], np.where(a["victim"] < 5, 1.0, -1.0), 0)
    traded = a["reply"] <= 128
    r = a["r"]
    x = a["rich"]
    out = dict(y=a["win"][: len(src)])
    for k, tr, te in folds(b, a["src"]):
        weights = tr / np.bincount(r)[r]
        weights *= 500 / weights.sum(1, keepdims=True)
        rate = add(bank[3]["edge"], bank[3][k + "motion"], len(i))
        out[k + "warp"] = anchor[k + "warp"]
        for name, design in [("plain", event[:, None]), ("return", np.c_[event, event * traded])]:
            w = fit(np.c_[x, design], a["win"], weights, 3)[te]
            base = w[:, 0] + (x * w[:, 1 : x.shape[1] + 1]).sum(1)
            logit = base[i] + sign * w[i, x.shape[1] + 1]
            price = expit(logit)
            if name == "return":
                price += rate * (expit(logit + sign * w[i, -1]) - price)
            change = price - expit(base[i])
            original = dict(mixture(k, f, bank))["avg"]
            mass = original[e] + original[rev]
            for tag in ["original", "motion", "base", "now", "cue", "lag", "wrong", "half"]:
                direction = (
                    original[e] / mass
                    if tag == "original"
                    else fight[k + tag]
                    if tag != "half"
                    else 0.5 * (original[e] / mass + fight[k + "motion"])
                )
                q = np.zeros_like(original)
                q[e] = mass * direction
                q[rev] = mass * (1 - direction)
                val = expit(base) + np.bincount(i, q * change)
                out[k + name + tag] = (anchor[k + "warp"] + val[: len(src)] - anchor[k + "deathsidenow"]).clip(0, 1)
    np.savez(store("turn"), **out)


if __name__ == "__main__":
    main()
