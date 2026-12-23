"""Test a sampled open line as an auxiliary target for later counterfire."""

import numpy as np
from crocoitefocusshift16 import fit
from crocoitewhonet16 import ROOT, development, g, layout, sample, tensor, torch
from crocoitewhospace16 import geometry
from crocoitewhowindow16 import FILE as WINDOW

FILE = ROOT / "crocoitewhobridge-shot-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    make, _, _ = geometry(z, w, slot, pos, group, xx)
    with np.load(WINDOW) as f:
        np.testing.assert_array_equal(w, f["w"])
        np.testing.assert_array_equal(slot, f["slot"])
        line = f["first"] <= 80
    t = pack(masks["all"])[2][pos >= 0]
    hit = np.isfinite(t)
    y = tensor((2 * (2 * line + hit.astype(int)) + hit).astype(np.int64))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "zero", "swap", "reverse", "still", "clear", "direct", "hidden"):
            if split != "strict" and mode in ("reverse", "still", "clear"):
                continue
            x = make(mode).astype("f")
            train = tr[:, w] & masks["hidden" if mode == "hidden" else "all"]
            p = np.mean([fit(x, y, train, te[:, w], s, mode)[take] for s in (321, 322, 323)], 0)
            b[split + "_" + mode] = p[:, 4:] if mode == "direct" else p[:, :4]
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
