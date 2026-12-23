"""Test if nearby windows in static cover identify the first supporter."""

import numpy as np
from crocoitewhonet16 import ROOT, at, development, fit, g, layout, sample, torch
from crocoitewhorays16 import AXIS
from crocoitewhorays16 import FILE as RAYS

FILE = ROOT / "crocoitewhospace-peek-local.npz"


def geometry(z, w, slot, pos, group, xx):
    with np.load(RAYS) as f:
        np.testing.assert_array_equal(f["w"], w)
        np.testing.assert_array_equal(f["slot"], slot)
        free, wall, opened = [f[k] for k in ("free", "wall", "opened")]

    def motion(lo, hi):
        delta = at(z, hi)[w, slot, :3] - at(z, lo)[w, slot, :3]
        delta[:, 2] = 0
        return delta / np.linalg.norm(delta, axis=1, keepdims=True).clip(16)

    current = motion(0, 16)
    old = motion(-16, 0)
    size = (pos >= 0).sum(1)
    col = np.arange(len(w)) - np.repeat(np.cumsum(size) - size, size)
    peer = pos[group, (col + 1) % size[group]]

    def make(mode):
        mask = opened
        if mode == "clear":
            mask = wall
        if mode == "space":
            mask = free
        v = current
        if mode == "reverse":
            v = -v
        if mode == "old":
            v = old
        if mode == "other":
            v = v[peer]
        if mode == "swap":
            mask = mask[peer]
        if mode == "still":
            v = v * 0
        align = v @ AXIS.T
        along = align[:, None, :] * mask
        contrast = (mask * np.roll(align[:, None, :], 2, axis=2)).mean(2)
        geo = np.c_[free.mean(2), mask.mean(2), mask.any(2), along.max(2), along.mean(2), np.abs(contrast)]
        if mode == "zero":
            geo *= 0
        if mode == "solo":
            return geo
        return np.c_[xx["sequence" if mode == "sequence" else "full"], geo]

    return make, opened, current


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    visible = pack(masks["opening"])[0]
    make, _, _ = geometry(z, w, slot, pos, group, xx)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in (
            "full",
            "zero",
            "swap",
            "reverse",
            "old",
            "other",
            "still",
            "clear",
            "space",
            "sequence",
            "solo",
            "hidden",
        ):
            if split != "strict" and mode not in ("full", "zero", "swap", "still", "clear", "hidden"):
                continue
            x = make(mode).astype("f")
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
