"""Separate own from surrounding gunfire and step indicators."""

import numpy as np
from crocoitephenakiteroll16 import ROOT, data, development, fit, g, sample, torch

FILE = ROOT / "crocoitephenakitecue-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = data(z)
    i = a["s"][a["q"]]
    print(len(i), a["y"].mean(0), flush=True)
    inputs = {
        name: make(name)
        for name in ("no_shot", "no_step", "no_self_shot", "no_self_step", "no_other_shot", "no_other_step")
    }
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in inputs.items():
            y = a["y"].copy()

            a[split + "_" + mode] = fit(x, y, tr[:, i], te[:, i], 853, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
