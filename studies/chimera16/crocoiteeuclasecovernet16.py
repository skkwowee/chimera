"""Forecast trade support before the victim is known."""

import numpy as np
from crocoiteeuclasecoverlabel16 import FILE as LABEL
from crocoiteeuclasepathcast16 import RAYS, ROOT, WALL, build_inputs, design, development, fit, g, sample, torch
from crocoitephenakiteroll16 import rotate

FILE = ROOT / "crocoiteeuclasecovernet-local.npz"


def cover(a):
    with np.load(RAYS) as f, np.load(WALL) as w:
        keys = f["q"] * 4 + f["j"]
        k = np.searchsorted(keys, a["q"] * 4 + a["j"])
        now = f["now"]
        sight = w["line"] & (w["angle"] <= 45) & (now[:, None, :, 14, None] <= 0)
        aim = np.exp(-w["angle"] / 12) * sight
    u = a["u"]
    perm = rotate(now[:, :, 5] > 0)

    def block(h, mode):
        r = 0 if mode == "freeze" else h
        watch = sight[k, h, u]
        threat = sight[k, h, :, u]
        buddy = sight[:, r].sum(1)[k] - sight[k, r, u]
        aim_help = aim[:, r].sum(1)[k] - aim[k, r, u]
        rival = np.arange(10) // 5 != u[:, None] // 5
        buddy *= rival
        aim_help *= rival
        if mode == "wrong":
            buddy = np.take_along_axis(buddy, perm[k], axis=1)
            aim_help = np.take_along_axis(aim_help, perm[k], axis=1)
        pressure = aim[k, h, :, u]
        cols = [
            (buddy * watch).sum(1),
            (buddy * threat).sum(1),
            (buddy * pressure).sum(1),
            (aim_help * threat).sum(1),
            (aim_help * pressure).sum(1),
            (threat & (buddy == 0)).sum(1),
            (watch & (buddy == 0)).sum(1),
            buddy.max(1),
            aim_help.max(1),
        ]
        return np.column_stack(cols).astype("f")

    def make(mode):
        v = np.column_stack([block(h, mode) for h in (0, 1, 2, 3)])
        return v if mode != "none" else v * 0

    return make


def inputs(z):
    a, make = build_inputs(z)
    cast = design(a, make)
    with np.load(LABEL) as b:
        for k in ("q", "j", "s", "u"):
            np.testing.assert_array_equal(a[k], b[k])
        a["y"] = b["y"]
    helper = cover(a)
    base = cast("full")
    base[:, -33:].reshape(-1, 3, 11)[:, :, 9:] = 0

    def feature(mode):
        x = cast("none") if mode == "static" else base
        return np.c_[x, helper("none" if mode == "static" else mode)]

    return a, feature


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = inputs(z)
    i = a["s"][a["q"]]
    xx = {k: make(k) for k in ("full", "none", "wrong", "freeze", "static")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*xx.items(), ("direct", xx["full"])]:
            y = a["y"].copy()
            if mode == "direct":
                y[:, 3:] = 0
            a[split + "_" + mode] = fit(x, y, tr[:, i], te[:, i], 1009, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
