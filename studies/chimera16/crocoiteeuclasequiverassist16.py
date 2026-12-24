"""Pool post-impact clocks and refit teammate risk for all live nonparticipants."""

import numpy as np
from crocoiteeuclasequivernet16 import SPLITS, fit, panel, store
from scipy.special import expit


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(store("ally")) as a, np.load(store("land")) as n:
        i = q[n["i"][a["i"]]]
        y = a["y"] * 1.0
        h = a["base"]
        p = np.c_[h, a["range"]]
        m = np.c_[p, a["motion"]]
        s = np.c_[m, a["view"]]
        out = {}
        for name, x in dict(
            base=h,
            range=p,
            rotate=np.c_[h, a["rotate"]],
            motion=m,
            sight=s,
            old=np.c_[m, a["past"]],
            swap=np.c_[m, a["swap"]],
            cue=np.c_[s, a["action"]],
            fake=np.c_[s, a["wrong"]],
            turn=np.c_[s, a["view"][:, 2] - a["past"][:, 2]],
        ).items():
            for split in SPLITS:
                k = split + "_"
                tr = b[k + "tr"][:, i]
                te = b[k + "te"][:, i].argmax(0)
                w = fit(x, y, tr, 55)[te]
                out[k + name] = expit(w[:, :, 0] + np.einsum("ik,ijk->ij", x, w[:, :, 1:]))
            print(name)
        np.savez(store("assist"), **out)


if __name__ == "__main__":
    main()
