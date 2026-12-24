"""Does a covering player's turn add anything after geometry, movement and pre-kill cue flags?"""

import numpy as np
from crocoiteeuclasebraiddata16 import axis, bearings, project, read, rotate, spool, store
from crocoiteeuclasebraidfit16 import data, designs, folds, predict


def features(o, f, h):
    i, j = f["i"], f["j"]
    u = o["u"][i]
    k = np.arange(10)[None]
    guard = o["live"][i] & (k // 5 == u[:, None] // 5) & (k != u[:, None])
    x = o["x"].astype(float)
    row = np.maximum.accumulate(np.where(o["lag"] == 0, np.arange(len(o["lag"])), 0))
    np.testing.assert_array_equal(o["event"][row], o["event"])
    alt = rotate(o["live"])[i, j]

    def before(slot):
        return o["cue"][row[i], :31, slot].any(1).astype(float)

    prior = before(j)
    a = x[:, 2]
    z = x[:, -1]

    def best(v):
        return (v * guard).max(1)

    def close(p):
        return np.exp(-np.linalg.norm(p[i, :, 2:5] - p[i, j, None, 2:5], axis=-1) / 650)

    def align(p, q):
        err = project(axis(p)[:, :, None], bearings(q))[i, :, j]
        return np.exp(-err / 15)

    pair = dict(designs(o, f, h))["pair"]
    old = align(a, a)
    current = align(z, z)
    static = align(a, z)
    swapped = z[np.arange(len(z))[:, None], rotate(o["live"])]
    wrong = align(swapped, z)
    state = np.c_[pair, guard.sum(1), h["cover"][:, 0], best(close(a)), best(close(z)), prior]
    yield "space", state
    initial = np.c_[state, best(old), best(static)]
    yield "initial", initial
    for name, gaze in [("turn", current), ("swap", wrong), ("move", static)]:
        delta = gaze - (old if name == "move" else static)
        change = np.c_[best(delta.clip(0)), best((-delta).clip(0))]
        yield name, np.c_[initial, best(gaze), change]
        if name == "turn":
            for label, cue in [("cue", prior), ("fake", before(alt))]:
                yield label, np.c_[initial, best(gaze), change, cue[:, [0]] * change, cue[:, [1]] * change]


def main():
    b, *_ = data()
    o = read("data", spool)
    f = read("field", spool)
    h = read("data", store)
    i = f["i"]
    r = o["r"][i]
    out = {}
    for name, x in features(o, f, h):
        for k, tr, te in folds(b, o["src"][i]):
            for target, y in dict(safe=h["safe"], lost=h["lost"]).items():
                out[k + name + target] = predict(x, y, r, tr, te, r >= 0, 5)
        print(name, flush=True)
    np.savez(store("turn"), **out)


if __name__ == "__main__":
    main()
