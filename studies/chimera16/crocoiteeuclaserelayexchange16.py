"""Separate postplant access, cover and pair cues from two-second casualty branches."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclaserelayweight16 import SPLITS, panel, predict, store
from scipy.special import expit


def pool(n, a, values):
    i, j = a["i"], a["j"]
    out = []
    for v in values:
        team = np.zeros((len(n["r"]), 10))
        np.maximum.at(team, (i, j), v)
        team = team.reshape(-1, 2, 5)
        out.extend([team.max(2), team.sum(2)])
    return np.hstack(out)


def designs(a, n, f):
    x = f["access"]
    v = np.c_[x, f["sight"]]
    sound = np.c_[v, f["sound"]]
    yield "static", f["static"]
    yield "access", x
    yield "stale", np.c_[x, f["stale"]]
    yield "vision", v
    yield "teams", sound
    focus = np.exp(-a["basic"][:, 2] * 2)
    near = np.exp(-a["dist"] / 700)
    gap = np.c_[sound, pool(n, a, [focus, near, focus * near])]
    yield "range", gap
    for name, key in [("cue", "sound"), ("wrong", "wrong")]:
        fire, step = a[key][:, :4].reshape(-1, 2, 2).max(1).T
        yield name, np.c_[gap, pool(n, a, [focus * near * fire, focus * near * step])]


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(store("grid")) as n, np.load(store("pair")) as a, np.load(store("roster")) as f:
        i = q[n["i"]]
        y = b["win"][i]
        death = (f["delay"] <= 128).reshape(-1, 2, 5).any(2)
        state = death[:, 0] * 1 + 2 * death[:, 1]
        out = dict(state=state, y=y)
        print(np.bincount(state))
        for name, x in designs(a, n, f):
            for split in SPLITS:
                k = split + "_"
                tr = b[k + "tr"][:, i]
                te = b[k + "te"][:, i].argmax(0)
                direct = predict(x, y, tr, te, 200)
                t = predict(x, death[:, 0], tr, te, 200)
                w = fit(np.c_[x, death[:, 0]], death[:, 1], tr, 200)[te]
                intercept = w[:, 0] + (x * w[:, 1:-1]).sum(1)
                u, v = expit(intercept[:, None] + w[:, -1, None] * np.arange(2)).T
                law = np.c_[(1 - t) * (1 - u), t * (1 - v), (1 - t) * u, t * v]
                out[k + name] = np.c_[direct, law]
                if name in ("access", "vision"):
                    s = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
                    erase = (f["live"].reshape(-1, 2, 5).sum(2)[:, None] == 1) * s[None]
                    block = np.concatenate([np.broadcast_to(s, erase.shape), erase], 2)
                    w = fit(np.c_[x, block[np.arange(len(x)), state]], y, tr, 100)[te]
                    offset = w[:, 0] + (x * w[:, 1:-4]).sum(1)
                    out[k + name + "Price"] = expit(offset[:, None] + np.einsum("ijk,ik->ij", block, w[:, -4:]))
            print(name)
        np.savez(store("exchange"), **out)


if __name__ == "__main__":
    main()
