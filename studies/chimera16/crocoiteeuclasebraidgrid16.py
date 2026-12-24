"""Test whether an attack is covered on each end of a scheduled duel."""

import numpy as np
from crocoiteeuclasebraiddata16 import deaths, read, store
from crocoiteeuclasespooltrain16 import data, expit, fit, folds, risk, weave


def options(h, z):
    base = dict(risk(h, z))["now"]
    yield "now", base
    i, u, v = h["i"], h["u"], h["v"]
    key = i * 100 + u * 10 + v
    rev = np.searchsorted(key, i * 100 + v * 10 + u)
    np.testing.assert_array_equal(key[rev], i * 100 + v * 10 + u)
    starts = np.r_[0, np.flatnonzero(np.diff(i)) + 1]

    def peak(x):
        return np.maximum.reduceat(x, starts, axis=0)

    def diff(x):
        return peak(x * (u < 5)) - peak(x * (u >= 5))

    focus = z["now"][:, 0]
    open_ = z["now"][:, 2]
    for name, source in [("cover", "help"), ("fake", "fake"), ("prior", "before")]:
        other = z[source]
        a = other[:, 0]
        c = other[:, 1]
        yield name, np.c_[base, diff(focus * a), diff(open_ * a), diff(focus * c), diff(open_ * c)]
        if name == "cover":
            own = other[rev]
            yield (
                "cross",
                np.c_[
                    base,
                    diff(focus * own[:, 0]),
                    diff(open_ * own[:, 0]),
                    diff(focus * own[:, 1]),
                    diff(open_ * own[:, 1]),
                ],
            )
            edge = focus * (1 - a)
            safe = open_ * (1 - c)
            yield "edge", np.c_[base, diff(edge), diff(safe), diff(edge * own[:, 0]), diff(safe * own[:, 1])]
            for tag in ["sound", "other"]:
                cue = z[tag].astype(float)
                yield tag, np.c_[base, *[diff(edge * q) for q in cue.T], *[diff(safe * q) for q in cue.T]]


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    r = h["r"]
    n = int(h["size"])
    ix = np.flatnonzero(h["yes"])
    live = np.zeros(len(r), bool)
    dt = deaths(h, ix, h["actor"][ix])
    assert (dt > h["dt"][ix]).all()
    live[ix] = dt > 128
    state = np.where(h["yes"], 1 + (h["actor"] >= 5) + 2 * live, 0)
    print(np.bincount(state), flush=True)
    block = np.eye(5)[state, 1:]
    out = dict(state=state[:n])
    for name, x in options(h, z):
        for k, tr, te in folds(b, h["src"]):
            w = tr / np.bincount(r)[r]
            w *= 500 / w.sum(1, keepdims=True)

            def prob(y, keep, pen=10, x=x, w=w, te=te):
                weight = w[:, keep].copy()
                weight *= 500 / weight.sum(1, keepdims=True)
                c = fit(x[keep], y[keep], weight, pen)[te[:n]]
                return expit(c[:, 0] + (c[:, 1:] * x[:n]).sum(1))

            if name == "now":
                c = fit(np.c_[x, block], h["win"], w, 3)[te[:n]]
                off = c[:, 0] + (c[:, 1:-4] * x[:n]).sum(1)
                out[k + "price"] = expit(off[:, None] + np.c_[np.zeros(n), c[:, -4:]])
            p = prob(h["yes"], r >= 0)
            t = prob(h["actor"] < 5, h["yes"])
            a = prob(live, h["yes"] & (h["actor"] < 5))
            c = prob(live, h["yes"] & (h["actor"] >= 5))
            mass = np.c_[1 - p, p * t * (1 - a), p * (1 - t) * (1 - c), p * t * a, p * (1 - t) * c]
            np.testing.assert_allclose(mass.sum(1), 1)
            out[k + name] = mass
            out[k + name + "direct"] = prob(h["win"], r >= 0, 3)
        print(name, flush=True)
    np.savez(store("grid"), **out)


if __name__ == "__main__":
    main()
