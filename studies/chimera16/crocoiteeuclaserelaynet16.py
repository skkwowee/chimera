"""Independent aim, turn and directed hit regressions at fixed postplant clocks."""

import numpy as np
from crocoiteeuclasequivernet16 import fit
from crocoiteeuclaserelayweight16 import SPLITS, panel, store
from scipy.special import expit


def inputs(a):
    motion = np.c_[a["basic"], a["motion"]]
    team = np.c_[motion, a["totals"], a["block"]]
    sound = a["sound"]
    idx = np.arange(12)
    return dict(
        base=a["basic"],
        motion=motion,
        totals=np.c_[motion, a["totals"]],
        team=team,
        step=np.c_[team, sound[:, idx % 2 == 1]],
        fire=np.c_[team, sound[:, idx % 2 == 0]],
        sound=np.c_[team, sound],
        wrong=np.c_[team, a["wrong"]],
        binary=np.c_[team, sound[:, :4].reshape(-1, 2, 2).max(1)],
    )


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(store("grid")) as n, np.load(store("pair")) as a:
        i = q[n["i"][a["i"]]]
        y = np.c_[a["align"] <= 64, a["turn"] <= 64, a["hit"] <= 128] * 1.0
        out = dict(y=y)
        for name, x in inputs(a).items():
            for split in SPLITS:
                k = split + "_"
                tr = b[k + "tr"][:, i] & ~a["missing"]
                te = b[k + "te"][:, i].argmax(0)
                w = fit(x, y, tr, 400)
                out[k + name] = expit(w[te, :, 0] + np.einsum("ik,ijk->ij", x, w[te, :, 1:]))
            print(name, flush=True)
        np.savez(store("net"), **out)


if __name__ == "__main__":
    main()
