"""Factor state shrinkage and tactical mixture using the same fixed folds."""

import numpy as np
from crocoiteeuclaseknellprice16 import SPLITS, design, drift, fit, load, load_data, store, truth
from scipy.special import expit


def main():
    b, z, _, _ = load()
    f, designs = load_data()
    with np.load(drift("clock")) as a:
        c = dict(a)
    actual = truth(f).argmax(1)
    fields = {name: (x, y) for name, x, y in design(b, z, *designs["flags"], c)}
    out = {}
    for name in ("state", "direct", "flat", "joint"):
        x, field = fields[name if name != "state" else "flat"]
        if name == "state":
            field = None
        design1 = x if field is None else np.c_[x, field[np.arange(len(x)), actual]]
        for penalty in (35, 70, 120, 240, 480):
            for split in SPLITS:
                tr = b[split + "_tr"] & f["keep"]
                w = fit(design1, b["win"], tr, penalty)[b[split + "_te"].argmax(0)]
                q = w[:, 0] + (x * w[:, 1 : x.shape[1] + 1]).sum(1)
                if field is not None:
                    q = q[:, None] + (field * w[:, None, 1 + x.shape[1] :]).sum(2)
                out[split + "_" + name + str(penalty)] = expit(q)
        print(name)
    np.savez(store("scale"), **out)


if __name__ == "__main__":
    main()
