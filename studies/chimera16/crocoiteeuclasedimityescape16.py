"""Integrate predicted return-fire risk over possible victim slots, with no realized duel as input."""

import numpy as np
from crocoiteeuclasedimitycache16 import data
from crocoiteeuclasedimitysupport16 import folds, pop, read, store, weave
from crocoiteeuclasehingeduel16 import expit, fit
from crocoiteeuclaselumenfield16 import rotate


def features(a, f):
    i, j, v = a["i"], a["u"], a["v"]
    send, recv = f["sender"], f["receiver"]
    h, p = f["h"], f["j"]
    index = np.full((len(a["r"]), 10), -1)
    index[h, p] = np.arange(len(h))
    alt = index[h, rotate(index >= 0)[h, p]]
    assert (alt >= 0).all()
    edge = np.full((len(a["r"]), 10, 10), -1)
    edge[i, j, v] = np.arange(len(i))
    rev = edge[i, v, j]
    assert (rev >= 0).all()

    def best(z):
        q = np.zeros(len(h))
        np.maximum.at(q, send, z)
        return q

    line = read("sweep", store)["drift"].mean(1)
    focus = f["focus"]
    threat = focus[rev] * (0.25 + 0.75 * line[rev])

    def team(z):
        allies = np.bincount(recv, z)[recv] - z
        return np.c_[best(allies), best(allies * threat), best(allies * f["near"])]

    now = team(focus * f["clear"])
    path = team(focus * line)
    fire, step = a["cues"][i, :, v].any(1).T
    cue = np.c_[best(threat * fire), best(threat * step), f["past"]]
    base = np.c_[f["space"], f["move"], f["now"], best(threat)]
    yield "count", f["space"][:, :4]
    yield "own", base
    yield "now", np.c_[base, now]
    yield "path", np.c_[base, now, path]
    yield "swap", np.c_[base, now[alt], path[alt]]
    yield "cue", np.c_[base, now, path, cue]


def main():
    b, _, src, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    h, p = f["h"], f["j"]
    r = a["r"]
    traded = a["reply"] <= 128
    assist = f["space"][:, 1] > 1
    actual = f["y"][:, 3]
    assert np.array_equal(np.bincount(h, actual * traded[h]), traded)
    eligible = actual & assist
    ix = h[eligible]
    out = {}
    for tag, x in features(a, f):
        for k, tr, te in folds(b, a["src"]):
            weights = tr[:, ix] / np.bincount(r[ix])[r[ix]]
            weights *= 500 / weights.sum(1, keepdims=True)
            coef = fit(x[eligible], traded[ix], weights, 20)[te[h]]
            out[k + tag] = expit(coef[:, 0] + (coef[:, 1:] * x).sum(1)) * assist
    sign = np.where(p < 5, 1, -1)
    y = np.bincount(h, sign * actual)
    state = a["rich"]
    out["y"] = a["win"][: len(src)]
    q = read("victim", store)
    anchor = read("value", pop)
    for k, tr, te in folds(b, a["src"]):
        weights = tr / np.bincount(r)[r]
        weights *= 500 / weights.sum(1, keepdims=True)
        coef = fit(np.c_[state, y, y * traded], a["win"], weights, 3)[te]
        base = coef[:, 0] + (coef[:, 1:-2] * state).sum(1)
        plain = expit(base[h] + sign * coef[h, -2])
        returned = expit(base[h] + sign * coef[h, -2:].sum(1))
        ref = expit(base) + np.bincount(h, q[k + "joint"] * (plain - expit(base[h])))
        for tag in ["count", "own", "now", "path", "swap", "cue"]:
            price = ref + np.bincount(h, q[k + "joint"] * out[k + tag] * (returned - plain))
            out[k + tag + "win"] = (anchor[k + "warp"] + price[: len(src)] - anchor[k + "deathsidenow"]).clip(0, 1)
    np.savez(store("escape"), **out)


if __name__ == "__main__":
    main()
