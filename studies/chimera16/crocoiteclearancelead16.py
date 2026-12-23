"""Test projected lines in the direction of travel, leaving clock,
sight, speed, pose and proximity controls identical across arms."""

import numpy as np
from crocoiteclearancemotion16 import FILE as CAST
from crocoiteclearanceopen16 import ROOT, build, development, fit, g, sample, torch

FILE = ROOT / "crocoiteclearancelead-forecast-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = build(z)
    s = a["s"]
    base = design("full")
    with np.load(CAST) as f:
        for key in ("s", "h", "p", "v"):
            np.testing.assert_array_equal(a[key], f[key])
        seen = f["seen"]
    _, j, b, n = np.unique(a["r"], return_index=True, return_inverse=True, return_counts=True)
    peer = j[b] + (np.arange(len(s)) - j[b] + 1) % n[b]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("forward", "reverse", "zero", "wrong", "self", "joint", "direct"):
            if split != "strict" and mode in ("self", "joint", "direct"):
                continue
            more = seen[:, int(mode == "reverse")].copy()
            if mode == "zero":
                more *= False
            if mode == "wrong":
                more = more[peer]
            if mode == "self":
                more[:, :, [1, 2, 4]] = False
            if mode == "joint":
                more[:, :, :2] = False
            x = np.c_[base, more.reshape(len(s), -1)]
            y = a["y"] if mode != "direct" else a["y"][:, 1:2]
            p = np.mean([fit(x, y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (337, 338)], 0)
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0)[:2], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
