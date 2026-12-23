"""Do hypothetical openings improve first-pair prediction as well?
The movement-reversal control holds current geometry fixed."""

import numpy as np
from crocoitetrionet16 import ROOT, K, V, development, fit, g, inputs, read, sample, torch
from crocoitetriopeek16 import EDGE, LINES

FILE = ROOT / "crocoitetriofirst-peek-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    a = read()
    d = development()[0]
    with np.load(EDGE) as f:
        s, live, y = f["s"], f["live"], f["pair"]
    legal = live[:, K] & live[:, V]
    _, design = inputs(z, a)
    base = design("full")
    with np.load(LINES) as f:
        line = f["out"]

    def make(mode):
        cols = [base]
        for src, dst in ((K, V), (V, K)):
            rays = line[:, src, dst]
            now = rays[:, :, 0]
            near = rays[:, :, 1:3].any(2)
            far = rays[:, :, 3:5].any(2)
            change = rays[:, :, 6 if mode == "reverse" else 5]
            add = np.stack([now, near, far, ~now & near, change, ~now & change], 2)
            if mode == "side":
                add[:, :, 4:] = False
            if mode == "zero":
                add *= False
            cols.append(add)
        return np.concatenate(cols, axis=2)

    save = dict(s=s)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("peek", "zero", "side", "reverse"):
            if split != "strict" and mode in ("side", "reverse"):
                continue
            p = fit(make(mode), legal, y, tr[:, s], te[:, s], 812)
            save[split + "_" + mode] = p
            print(split, mode, (p.argmax(1) == y).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
