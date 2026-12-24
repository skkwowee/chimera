"""Within-model projection deltas against fixed baselines and a direct pair race."""

import numpy as np
from crocoiteeuclasecalicoblend16 import add, data, folds, grid, pop, read, store, weave
from crocoiteeuclasehingeduel16 import expit, fit


def candidates(bank, k, f, direct):
    who, actor, target, _, victim = bank
    t, s = f["receiver"], f["sender"]
    for name, key, tag in [
        ("shape", "shape", "now"),
        ("motion", "joint", "motion"),
        ("lag", "earlier", "lag"),
        ("swap", "wrong", "wrong"),
    ]:
        left = victim[k + key][t] * who[k + tag]
        right = actor[k + key][s] * target[k + tag]
        yield name, left, right, (left + right) / 2
    for name, tag in [("wall", "now"), ("ray", "motion")]:
        pair = direct[k + tag]
        yield name, pair, pair, pair


def main():
    b, d, src, *_ = data()
    bank = grid()
    a = read("data", weave)
    f = read("field", pop)
    direct = read("direct", store)
    anchor = read("value", pop)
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
        warp = anchor[k + "warp"]
        out[k + "warp"] = warp
        for name, design in [("plain", event[:, None]), ("return", np.c_[event, event * traded])]:
            w = fit(np.c_[x, design], a["win"], weights, 3)[te]
            base = w[:, 0] + (x * w[:, 1 : x.shape[1] + 1]).sum(1)
            logit = base[i] + sign * w[i, x.shape[1] + 1]
            price = expit(logit)
            rates = {tag: add(bank[3]["edge"], bank[3][k + tag], len(i)) for tag in ["now", "motion", "lag", "swap"]}
            answer = expit(logit + sign * w[i, -1]) - price if name == "return" else 0
            baseline = {}
            for tag, *choices in candidates(bank, k, f, direct):
                rate = rates[{"wall": "now", "shape": "now", "ray": "motion"}.get(tag, tag)]
                effect = price - expit(base[i]) + rate * answer
                for role, q in zip(["victim", "actor", "avg"], choices, strict=True):
                    value = np.bincount(i, q * effect)[: len(src)]
                    if tag in ["wall", "shape"]:
                        baseline[role] = value
                    elif tag != "ray" or role == "avg":
                        out[k + name + role + tag] = (warp + value - baseline[role]).clip(0, 1)
    np.savez(store("match"), **out)


if __name__ == "__main__":
    main()
