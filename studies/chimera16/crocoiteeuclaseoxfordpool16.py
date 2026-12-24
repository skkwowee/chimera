"""Fixed attention over all live duels. No fitted pair predictions or outcomes enter training covariates."""

import numpy as np
from crocoiteeuclasehingeduel16 import expit, fit
from crocoiteeuclasetartanfit16 import data, folds, pairs, pop, read, sat, weave
from crocoiteeuclasetartanfit16 import store as tar


def store(k):
    return tar(k).with_name("crocoiteeuclaseoxford" + k + "-local.npz")


def pool(a, f, e, rev):
    z = read("field", sat)
    past = read("hit", tar)["gunpast"]
    ray = read("ray", pop)
    lag = read("lag", pop)
    s = f["sender"]
    aim = f["focus"]
    seen = aim * f["clear"]
    i = a["i"][e]

    def gap(x):
        return x[e] - x[rev]

    resource = f["space"][s, 4:8]
    speed = f["move"][s]
    basic = np.c_[resource, speed]
    vision = np.c_[basic, aim, seen, f["clear"], seen * f["near"], z["align"][:, -1], z["wall"][:, 1:3]]
    count = gap(f["space"][s, 1].astype(float))

    def reduce(w, x):
        weights = w / np.bincount(i, w)[i]
        out = np.zeros((len(a["r"]), x.shape[1]))
        np.add.at(out, i, weights[:, None] * gap(x))
        return np.c_[np.bincount(i, weights * count), out]

    near = f["near"][e]
    yield "base", reduce(0.01 + near, basic)
    current = 0.01 + near + np.maximum(aim[e], aim[rev]) + 3 * np.maximum(seen[e], seen[rev])
    yield "now", reduce(current**2, vision)
    for tag, line in [("motion", ray["drift"]), ("wrong", ray["wrong"]), ("back", lag["reverse"]), ("lag", lag["lag"])]:
        projected = aim * line.mean(1)
        x = np.c_[vision, projected, line[:, :2].mean(1) * aim, line[:, 2:].mean(1) * aim]
        w = current + 2 * np.maximum(projected[e], projected[rev])
        yield tag, reduce(w**2, x)
        if tag == "motion":
            yield "flat", reduce(np.ones(len(w)), x)
            yield "sharp", reduce(w**4, x)
            y = np.c_[x, past, f["past"][s], z["delta"], z["speed"][:, 1] - z["speed"][:, 2]]
            yield "history", reduce(w**2, y)
            support = np.c_[y, f["assist"][s, :2]]
            yield "cover", reduce(w**2, support)
            for name, idx in [("cue", np.arange(len(s))), ("fake", z["other"])]:
                pulse = z["burst"][idx]
                yield name, reduce(w**2, np.c_[support, z["full"][idx], pulse * z["delta"][:, None]])


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    e, rev, *_ = pairs(a)
    mask = a["yes"]
    y = a["actor"] < 5
    r = a["r"]
    out = {}
    for tag, x in pool(a, f, e, rev):
        for k, tr, te in folds(b, a["src"]):
            m = tr[:, mask] / np.bincount(r[mask])[r[mask]]
            m *= 500 / m.sum(1, keepdims=True)
            coef = fit(x[mask], y[mask], m, 20)[te]
            out[k + tag] = expit(coef[:, 0] + (coef[:, 1:] * x).sum(1))
        print(tag, flush=True)
    np.savez(store("pool"), **out)


if __name__ == "__main__":
    main()
