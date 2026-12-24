"""Separate alignment, smoke and flash estimates for predicting a specific helper."""

import numpy as np
from crocoiteeuclasequivernet16 import SPLITS, fit, panel, store
from scipy.special import expit


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(store("ally")) as a, np.load(store("land")) as n:
        i = q[n["i"][a["i"]]]
        wall, clear, aim, awake, lock, back = a["view"].T
        y = a["y"][:, :1] * 1.0
        m = np.c_[a["base"], a["range"], a["motion"]]
        out = {}
        for name, x in dict(
            angle=np.c_[m, aim],
            wall=np.c_[m, aim, wall, aim * wall],
            smoke=np.c_[m, aim, wall, clear, aim * clear],
            flash=np.c_[m, aim, wall, clear, lock, awake],
            reverse=np.c_[m, aim, wall, clear, lock, awake, back],
            turn=np.c_[m, aim, wall, clear, lock, awake, back, a["past"][:, 2], a["past"][:, 4]],
        ).items():
            for split in SPLITS:
                k = split + "_"
                tr = b[k + "tr"][:, i]
                te = b[k + "te"][:, i].argmax(0)
                w = fit(x, y, tr, 55)[te, 0]
                out[k + name] = expit(w[:, 0] + (x * w[:, 1:]).sum(1))
            print(name)
        np.savez(store("aim"), **out)


if __name__ == "__main__":
    main()
