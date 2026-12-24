"""Learn direct and plant-mediated predictions with status and travel slack."""

import numpy as np
from crocoiteeuclasenorthnet16 import SPLITS, fit, panel, pool, regress, store
from scipy.special import expit


def contexts(base):
    with np.load(store("bomb")) as a:
        v = dict(a)
    with np.load(store("field")) as a:
        site = pool(a["site"])
        guard = pool(a["guard"])
    x = np.c_[base, v["time"]]
    yield "clock", x
    yield "status", np.c_[x, v["status"]]
    yield "site", np.c_[x, site, v["status"]]
    for name in ("carry", "line", "wrong"):
        yield name, np.c_[x, site, v["status"], v[name]]
    yield "guard", np.c_[x, guard, v["status"], v["carry"]]
    yield "lean", np.c_[base, v["status"], v["carry"][:, [0, 1, 7]]]
    yield "risk", np.c_[base, v["status"][:, [0, 1, 3, 6, 7]], v["carry"][:, [0, 1, 6, 7]]]


def main():
    b, z, d, q, base, keep, site, plant = panel()
    y = b["win"][q]
    out = {}
    for name, x in contexts(base):
        for split in SPLITS:
            tr = b[split + "_tr"][:, q] & keep
            te = b[split + "_te"][:, q].argmax(0)
            direct = regress(tr, te, x, y)
            soon = regress(tr, te, x, plant <= 768)
            w = fit(np.c_[x, plant <= 768], y, tr, 120)[te]
            value = expit((w[:, 0] + (x * w[:, 1:-1]).sum(1))[:, None] + w[:, -1, None] * np.arange(2))
            out[split + "_" + name] = np.c_[direct, soon, value]
        print(name)
    np.savez(store("clock"), **out)


if __name__ == "__main__":
    main()
