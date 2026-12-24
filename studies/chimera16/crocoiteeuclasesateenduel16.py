"""Compare angular precision, stop timing and turns relative to earlier sound-source locations."""

import numpy as np
from crocoiteeuclasecalicofight16 import expit, features, fit, pairs
from crocoiteeuclasesateenstage16 import data, folds, pop, read, store, weave


def designs(a, f, e, rev):
    z = read("field", store)

    def gap(x):
        return x[e] - x[rev]

    base = dict(features(a, f, e, rev))["motion"]
    yield "base", base
    aim = z["align"]
    s = f["sender"]
    speed = z["speed"]

    def detail(t):
        precision = aim[:, t].max(1)
        stop = (speed[:, t] < 0.28).astype(float)
        return np.c_[aim[:, t], stop, stop * precision, precision * f["clear"], precision * z["wall"][:, t]]

    aimstate = np.c_[base, gap(detail(-1))]
    yield "aim", aimstate
    yield "old", np.c_[base, gap(detail(-2))]
    yield "other", np.c_[base, gap(detail(-1)[z["other"]])]
    fire, step = z["full"].T
    current = np.c_[f["past"][s], fire, step, z["wall"][:, 1:3], speed[:, 1] - speed[:, 2], z["delta"]]
    history = np.c_[aimstate, gap(current)]
    yield "history", history
    support = f["assist"][:, :2]
    yield "support", np.c_[history, gap(support[s])]
    dist = np.exp(-z["dist"] / 900)
    hidden = ~z["wall"][:, 1]

    def cue(pulse, d):
        return np.c_[pulse, pulse * d[:, None], pulse * (d * dist * hidden)[:, None]]

    for tag, pulse in [
        ("fresh", z["fresh"]),
        ("burst", z["burst"]),
        ("recent", z["recent"]),
        ("reassign", z["fresh"][z["other"]]),
    ]:
        yield tag, np.c_[history, gap(cue(pulse, z["delta"]))]
    yield "turnswap", np.c_[history, gap(cue(z["fresh"], z["delta"][z["other"]]))]
    yield "flags", np.c_[history, gap(z["fresh"].astype(float))]


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    e, rev, yes, y = pairs(a)
    i = a["i"][e]
    r = a["r"][i]
    out = {}
    for tag, x in designs(a, f, e, rev):
        for name, mask in [("all", yes), ("early", yes & (a["dt"][i] <= 32)), ("late", yes & (a["dt"][i] > 32))]:
            for k, tr, te in folds(b, a["src"]):
                w = tr[:, i[mask]] / np.bincount(r[mask])[r[mask]]
                w *= 500 / w.sum(1, keepdims=True)
                coef = fit(x[mask], y[mask], w, 20)
                pred = np.empty(len(i))
                for left in range(0, len(i), 30000):
                    sub = slice(left, left + 30000)
                    c = coef[te[i[sub]]]
                    pred[sub] = expit(c[:, 0] + (x[sub] * c[:, 1:]).sum(1))
                out[k + name + tag] = pred
        print(tag, flush=True)
    np.savez(store("duel"), **out)


if __name__ == "__main__":
    main()
