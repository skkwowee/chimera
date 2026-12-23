"""Separate C4 presentation from defender control of the dropped item.
Spatial access to its last release is a spectator approximation."""

import numpy as np
from crocoitepursesite16 import BAG, ROOT, build, fit, g, objective, torch
from crocoitepursesite16 import FILE as SITE

FILE = ROOT / "crocoitepurseaccess-split-local.npz"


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
    plain = make("carrier")
    full = make("full")
    cols = full[:, -5:]
    assert not plain[:, -5:].any()
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("plain", "all", "ground", "held", "static", "muted", "swap"):
            v = plain.copy()
            if mode == "swap":
                v = make("swap")
            if mode != "plain":
                v[:, -5:] = cols
            if mode == "ground":
                v[:, -5:] *= b["released"][:, None]
            if mode == "held":
                v[:, -5:] *= b["has"][:, None]
            if mode == "static":
                v[:, -2:] = 0
            if mode == "muted":
                v[:, 2] = 0
            bank = np.c_[x["both"], v].astype("f")
            b[split + "_" + mode] = fit(bank, y, tr[:, s], te[:, s], 778, True).sum(0)
        print(split, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
