"""Competing first ally forecasts with both ends of the ray moving."""

import numpy as np
from crocoitewhomutual16 import FILE as MOTION
from crocoitewhospace16 import ROOT, development, fit, g, geometry, layout, sample, torch

FILE = ROOT / "crocoitewhovel-both-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    visible = pack(masks["opening"])[0]
    make, _, _ = geometry(z, w, slot, pos, group, xx)
    with np.load(MOTION) as f:
        np.testing.assert_array_equal(w, f["w"])
        np.testing.assert_array_equal(slot, f["slot"])
        out = f["out"]
    cases = dict(
        full=[1, 2, 3],
        back=[4, 5, 6],
        old=[0, 0, 7],
        ally=[1, 0, 0],
        enemy=[0, 2, 0],
        zero=[0, 0, 0],
        alone=[1, 2, 3],
        hidden=[1, 2, 3],
    )
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, indices in cases.items():
            if split != "strict" and mode in ("old", "ally", "enemy"):
                continue
            extra = out[:, indices].copy()
            extra[:, np.array(indices) == 0] = False
            x = np.c_[make("zero" if mode == "alone" else "full"), extra.reshape(len(w), -1)].astype("f")
            labels = pack(masks["hidden" if mode == "hidden" else "all"])
            p = np.mean(
                [
                    fit(x, pos, group, tr[:, unique], te[:, unique], ids, visible, labels, seed, mode)
                    for seed in (215, 216, 217)
                ],
                0,
            )
            b[split + "_" + mode] = p
            print(split, mode, p[:, 4].mean(), flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
