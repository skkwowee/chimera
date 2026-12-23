"""Predict hazard allocation among live sources plus a residual token."""

import numpy as np
from crocoiteeuclasechainmass16 import FILE as MASS
from crocoiteeuclasechainnet16 import GRID, ROOT, development, fit, g, sample, torch, transform

FILE = ROOT / "crocoiteeuclasechainhealth-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(GRID) as a, np.load(MASS) as b:
        i = a["s"][a["q"]]
        y = b["y"]
        valid = a["live"]
        live = np.c_[valid, np.ones(len(i), bool)]
        xx = {}
        for mode in ("full", "freeze", "stale", "solo", "wrong", "mute", "nohurt", "nostep", "noshot"):
            x = transform(a, mode)
            token = x.sum(1, keepdims=True) / valid.sum(1)[:, None, None]
            xx[mode] = np.pad(np.concatenate([x, token], 1), ((0, 0), (0, 0), (0, 1))).astype("f")
            xx[mode][:, 5, -1] = 4
    out = {}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*xx.items(), ("simple", xx["full"]), ("time", xx["full"])]:
            lab = y.copy()
            if mode == "simple":
                lab[:, :, 1:] = 0
            if mode == "time":
                lab[:, :, 5:] = 0
            logits = fit(x, lab, live, tr[:, i], te[:, i], 506)
            odds = np.exp(logits.astype(float))
            pred = odds / (1 + odds.sum(1, keepdims=True))
            out[split + "_" + mode] = pred[:, :, :5].astype("f")
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
