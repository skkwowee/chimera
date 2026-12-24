"""Model shared target pressure in the early and conditional late damage races."""

import numpy as np
from crocoiteeuclasedimitycache16 import data
from crocoiteeuclasedimityfan16 import store
from crocoiteeuclasepoplincover16 import options
from crocoiteeuclasepoplinfit16 import fit, folds, read, weave
from crocoiteeuclasepoplinfit16 import store as pop


def stages(x, h, y, r, tr, te):
    no_early = np.bincount(h, y[:, 0]) == 0
    first = fit(x, y[:, 0], h, r, tr, te)
    late = fit(x, y[:, 1], h, r, tr & no_early, te)
    return np.c_[first, late * (1 - np.bincount(h, first)[h])]


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    out = {}
    for name, x in options(a, f):
        if name not in ["rayrange", "both", "wrong", "all"]:
            continue
        for k, tr, te in folds(b, a["src"]):
            out[k + name] = stages(x, f["h"], f["y"], a["r"], tr, te)
        print(name, flush=True)
    np.savez(store("support"), **out)


if __name__ == "__main__":
    main()
