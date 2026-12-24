"""Predict the next victim with reassigned velocity or equally long past velocity."""

import numpy as np
from crocoiteeuclasepoplinextra16 import fields
from crocoiteeuclasepoplinfit16 import data, designs, fit, folds, read, store, weave


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", store)
    out = {}
    for name, x in [("lag", dict(fields(f))["lag"]), ("wrong", dict(designs(f))["linewrong"])]:
        for k, tr, te in folds(b, a["src"]):
            out[k + name] = fit(x, f["y"][:, 3], f["h"], a["r"], tr, te)
        print(name, flush=True)
    np.savez(store("pseudo"), **out)


if __name__ == "__main__":
    main()
