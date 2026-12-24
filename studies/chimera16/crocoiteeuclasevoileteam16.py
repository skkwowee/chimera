"""Price the next directed exchange conditional on team state, then integrate over edges."""

import numpy as np
from crocoiteeuclasehingeduel16 import expit, fit
from crocoiteeuclasevoileduel16 import group
from crocoiteeuclasevoilefit16 import data, folds, predict, read, spool, store


def design(g, o, mode):
    h = g["h"]
    u = o["u"][g["ix"][h]]
    sign = np.where(g["a"] >= 5, 1, -1)
    if mode == "side":
        return sign[:, None]
    return np.c_[sign, sign * (g["b"] == u), sign * (g["a"] == u)]


def branch(x, y, event, r, tr, te):
    w = tr / np.bincount(r)[r]
    w *= 500 / w.sum(1, keepdims=True)
    coef = fit(np.c_[x, event], y, w, 10)[te]
    return coef[:, 0] + (coef[:, 1 : x.shape[1] + 1] * x).sum(1), coef[:, x.shape[1] + 1 :]


def main():
    b, *_ = data()
    o = read("data", spool)
    g = read("grid", store)
    z = read("race", store)
    ix = g["ix"]
    h = g["h"]
    f = read("field", spool)
    r = o["r"][ix]
    y = o["win"][ix]
    out = dict(y=y)
    for k, tr, te in folds(b, o["src"][ix]):
        for state in ["base", "now"]:
            x = f[state][ix]
            out[k + state] = predict(x, y, r, tr, te, r >= 0, 10)
            for role in ["side", "role"]:
                a = design(g, o, role)
                for j, task in enumerate(["aim", "hit", "kill"]):
                    event = group(g, z["y"][:, j, None] * a).sum(1)
                    logit, coef = branch(x, y, event, r, tr, te)
                    base = expit(logit)
                    change = expit(logit[h] + (coef[h] * a).sum(1)) - base[h]
                    for tag in ["oracle", "motion", "swap", "old", "now", "nowhelp", "nowcue", "damage"]:
                        q = z["y"][:, j] if tag == "oracle" else z[k + tag][:, j]
                        out[k + state + "_" + role + "_" + task + "_" + tag] = base + np.bincount(h, q * change)
        print(k, flush=True)
    np.savez(store("team"), **out)


if __name__ == "__main__":
    main()
