"""Competing proxy for an opportunity. A verified firearm reply
can precede the first visible sample. Do not infer sight from a hit."""

import numpy as np
from crocoiterescuenet16 import ROOT, development, features, fit, g, layout, sample, targets, timing, torch
from crocoiterescuepair16 import pair

FILE = ROOT / "crocoiterescuehit-union-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    keep = masks["hidden"]
    s = w[keep]
    arm = features(z, w, slot, pos, group, xx)
    make = pair(z, s, slot[keep])
    y = targets(z, w, slot)[keep]
    hit = pack(keep)[2][pos >= 0][keep]
    death = timing(z)[1][s]
    early = hit <= 80
    live = early & (hit < death)
    union = (y[:, 2] > 0) | live
    truth = np.c_[union, live, early, y[:, 2], y[:, 8], y[:, 1]].astype("f")
    save = dict(w=s, slot=slot[keep], truth=truth)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "zero", "swap", "grid", "sequence", "direct"):
            x = arm(mode)[keep]
            if mode == "grid":
                x = np.c_[x, make(mode)].astype("f")
            label = truth[:, 1:2] if mode == "direct" else truth
            p = np.mean([fit(x, label, tr[:, s], te[:, s], seed).sum(0) for seed in (431, 432, 433)], 0)
            save[split + "_" + mode] = p
            print(split, mode, p.mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
