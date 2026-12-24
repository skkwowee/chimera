"""Early and delayed damage as competing stages. A unique early source rules out the late event."""

import numpy as np
from crocoiteeuclasepoplinfit16 import data, designs, fit, folds, read, store, weave


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", store)
    h = f["h"]
    no_early = np.bincount(h, f["y"][:, 0]) == 0
    out = {}
    opts = dict(designs(f))
    for name in ["now", "linedrift"]:
        x = opts[name]
        for k, tr, te in folds(b, a["src"]):
            early = fit(x, f["y"][:, 0], h, a["r"], tr, te)
            late = fit(x, f["y"][:, 1], h, a["r"], tr & no_early, te)
            kill = fit(x, f["y"][:, 3], h, a["r"], tr, te)
            delay = late * (1 - np.bincount(h, early)[h])
            out[k + name] = np.c_[early, delay, kill]
        print(name, flush=True)
    np.savez(store("sequence"), **out)


if __name__ == "__main__":
    main()
