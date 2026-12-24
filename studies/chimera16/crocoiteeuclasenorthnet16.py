"""Direct preplant winner, plant timing and symmetric destination estimates."""

import numpy as np
from crocoiteeuclaseknellprice16 import SPLITS, design, fit, load_data
from crocoiteeuclasenorthnav16 import drift, load, store
from scipy.special import expit


def panel():
    b, z, d, _ = load()
    f, designs = load_data()
    with np.load(drift("clock")) as a:
        c = dict(a)
    with np.load(store("nav")) as a:
        q = a["q"]
        site = a["site"]
        plant = a["plant"]
    direct = next(x for tag, x, _ in design(b, z, *designs["flags"], c) if tag == "direct")[q]
    return b, z, d, q, direct, f["keep"][q], site, plant


def pool(x):
    # Order by strongest attacker, retaining the runner-up site.
    ix = x[:, :, 0].argmax(1)
    i = np.arange(len(x))
    return np.c_[x[i, ix], x[i, 1 - ix]]


def regress(tr, te, x, y, pen=120):
    w = fit(x, y, tr, pen)[te]
    return expit(w[:, 0] + (x * w[:, 1:]).sum(1))


def destination(tr, te, x, y):
    x = x[:, 0] - x[:, 1]
    w = fit(np.vstack([x, -x]), np.r_[y, ~y], np.hstack([tr, tr]), 120)[te]
    return expit((w[:, 1:] * x).sum(1))


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(store("field")) as f:
        fields = dict(f)
    out = {}
    for name in (
        "base",
        "line",
        "site",
        "move",
        "arrive",
        "smoke",
        "face",
        "guard",
        "other",
        "rotate",
        "equip",
        "cue",
        "wrong",
    ):
        x = base if name == "base" else np.c_[base, pool(fields[name])]
        for split in SPLITS:
            tr = b[split + "_tr"][:, q] & keep
            te = b[split + "_te"][:, q].argmax(0)
            win = regress(tr, te, x, b["win"][q])
            soon = regress(tr, te, x, plant <= 768)
            dest = (
                np.full(len(q), 0.5)
                if name == "base"
                else destination(tr & (plant <= 768), te, fields[name], site == 1)
            )
            out[split + "_" + name] = np.c_[win, soon, dest]
        print(name)
    np.savez(store("net"), **out)


if __name__ == "__main__":
    main()
