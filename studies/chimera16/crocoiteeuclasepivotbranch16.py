"""Separate no-kill risk from side, victim and reply. Price a five-state tree."""

import numpy as np
from crocoiteeuclasenorthnet16 import SPLITS, fit, panel
from crocoiteeuclaseorbitgear16 import store as orbit
from crocoiteeuclaseorbitnet16 import predict
from crocoiteeuclasepivotevent16 import north, store
from scipy.special import expit


def price(x, mask, y, state, tr, te, site, weights):
    ix = np.where(mask)[0]
    outcomes = np.array([[0, 0, 0, 0], [1, 0, -1, 0], [1, 1, 0, -1], [1, 0, 1, 0], [1, 1, 0, 1]])
    train = np.c_[x[ix, site[ix] - 1], outcomes[state[ix]]]
    w = fit(train, y[ix], tr[:, ix], 60)[te]
    core = w[:, 0, None] + np.einsum("ijk,ik->ij", x, w[:, 1:-4])
    return (weights[:, :, None] * expit(core[:, :, None] + (w[:, -4:] @ outcomes.T)[:, None])).sum(1)


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(store("event")) as e, np.load(orbit("field")) as f, np.load(north("net")) as net:
        state = e["state"]
        obs = e["kill"]
        valid = keep & (state >= 0) & (state < 5)
        out = {}
        for name in ("roster", "stock", "race", "role", "hold", "cue"):
            x = f[name]
            for split in SPLITS:
                k = split + "_"
                tr = b[k + "tr"][:, q]
                te = b[k + "te"][:, q].argmax(0)
                w = net[k + "guard"][:, 2]
                weights = np.c_[w, 1 - w]

                def get(y, mask=valid, x=x, tr=tr, te=te, weights=weights):
                    return predict(x, y, mask, tr, te, site, weights, 120)[0]

                anykill = get(obs >= 0)
                ct = get(obs >= 25, valid & (obs >= 0))
                reply = get(e["tradeTick"] > 0, valid & (obs >= 0))
                early = get((obs >= 0) & (e["killTick"] <= 512))
                p = price(x, valid, b["win"][q], state, tr, te, site, weights)
                out[k + name] = np.c_[anykill, ct, reply, early, p]
            print(name)
        np.savez(store("branch"), **out)


if __name__ == "__main__":
    main()
