"""Hold access and global cues fixed, swap only site or pose fields."""

import numpy as np
from crocoitepursesite16 import BAG, ROOT, build, fit, g, objective, torch
from crocoitepursesite16 import FILE as SITE

FILE = ROOT / "crocoitepurselane-split-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z, d, a, x, _ = build()
    s = a["s"]
    b, make = objective(z, d, a)
    with np.load(SITE) as f:
        np.testing.assert_array_equal(f["s"], s)
        y = f["y"]
    with np.load(BAG) as f:
        b["active"] = f["held"][:, :, 1].any(1)
        drop = f["drop"]
    b.update(s=s, y=y, lethal=drop[:, 3] > 0)

    full = make("full")
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("plain", "all", "pose", "lane", "swaplane", "swappose"):
            v = full.copy()
            # First 7 fields are global. The next 6 describe personal
            # zone, HP, armor, gear, flash and incoming threat.
            if mode in ("plain", "lane"):
                v[:, 7:13] = 0
            if mode in ("plain", "pose"):
                v[:, 13:18] = 0
            if mode == "swaplane":
                v[:, 13:18] = make("swap")[:, 13:18]
            if mode == "swappose":
                v[:, 7:13] = make("swap")[:, 7:13]
            bank = np.c_[x["both"], v].astype("f")
            b[split + "_" + mode] = fit(bank, y, tr[:, s], te[:, s], 778, True).sum(0)
        print(split, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
