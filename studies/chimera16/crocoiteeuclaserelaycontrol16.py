"""A direct control with manpower interactions and matched outcome penalty."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclaserelayexchange16 import designs
from crocoiteeuclaserelayweight16 import SPLITS, panel, predict, store
from scipy.special import expit


def enhance(n, f):
    count = f["live"].reshape(-1, 2, 5).sum(2)
    t, c = count.T
    time = n["age"] / 2624
    diff = t - c
    hp = f["static"][:, 5]
    weapon = f["static"][:, 8]
    lone = np.minimum(t, c) == 1
    pair = np.c_[
        np.log(t / c),
        diff / (t + c),
        diff * lone,
        (t == 1),
        (c == 1),
        lone,
        weapon * lone,
        hp * lone,
        np.sign(diff),
        time * diff,
        time * lone,
        time * (c == 1),
    ]
    return pair


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with (
        np.load(store("grid")) as n,
        np.load(store("pair")) as a,
        np.load(store("roster")) as f,
        np.load(store("exchange")) as e,
    ):
        i = q[n["i"]]
        y = e["y"]
        state = e["state"]
        extra = enhance(n, f)
        out = {}
        for name, x in designs(a, n, f):
            if name not in ("access", "cue", "static"):
                continue
            for split in SPLITS:
                k = split + "_"
                tr = b[k + "tr"][:, i]
                te = b[k + "te"][:, i].argmax(0)
                for pen in (30, 100, 500):
                    out[k + name + str(pen)] = predict(x, y, tr, te, pen)
                rich = np.c_[x, extra]
                out[k + name + "Plus"] = predict(rich, y, tr, te, 100)
                if name == "access":
                    s = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
                    erase = (f["live"].reshape(-1, 2, 5).sum(2)[:, None] == 1) * s[None]
                    block = np.concatenate([np.broadcast_to(s, erase.shape), erase], 2)
                    w = fit(np.c_[rich, block[np.arange(len(x)), state]], y, tr, 100)[te]
                    offset = w[:, 0] + (rich * w[:, 1:-4]).sum(1)
                    out[k + "price"] = expit(offset[:, None] + np.einsum("ijk,ik->ij", block, w[:, -4:]))
            print(name)
    np.savez(store("control"), **out)


if __name__ == "__main__":
    main()
