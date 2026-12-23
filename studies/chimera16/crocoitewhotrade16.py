"""Per-player outcomes before plant. Exact trade, other damage before
victim death, later damage or none. Train on all eligible reports."""

import numpy as np
from crocoitefocusshift16 import fit
from crocoitepivotchain16 import labels
from crocoitewhonet16 import ROOT, development, g, layout, sample, tensor, torch
from crocoitewhospace16 import geometry

FILE = ROOT / "crocoitewhotrade-offset-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    make, _, _ = geometry(z, w, slot, pos, group, xx)
    code = labels(z, w)
    y = tensor((2 * code + (code == 0)).astype(np.int64))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in (
            "full",
            "zero",
            "swap",
            "reverse",
            "old",
            "still",
            "clear",
            "space",
            "direct",
            "hidden",
            "sequence",
        ):
            if split != "strict" and mode in ("reverse", "old", "space", "sequence"):
                continue
            x = make(mode).astype("f")
            train = tr[:, w] & masks["hidden" if mode == "hidden" else "all"]
            p = np.mean([fit(x, y, train, te[:, w], seed, mode)[take] for seed in (321, 322, 323)], 0)
            b[split + "_" + mode] = p[:, 4:] if mode == "direct" else p[:, :4]
            print(split, mode, p[:, 0].mean(), flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
