"""Frozen shooter geometry isolates the supporter's head turn.
Train on all eligible reports. Only openings enter held summaries."""

import numpy as np
from crocoitemapsitenet16 import cohort
from crocoitepivotnet16 import degrees, roll
from crocoitepivottransfer16 import ROOT, at, build, development, fit, g, sample, tensor, torch
from crocoitepulseally16 import prepare

FILE = ROOT / "crocoitepivotaim-frozen-local.npz"


def extra(z, w):
    _, masks, _ = prepare(z)
    r, i = np.where(masks["all"])
    u = i[cohort(z)[r]]
    before = at(z, -1)
    target = z["i"][w]
    peer = roll(masks["all"])[w, u]

    def turns(h, idx):
        current = at(z, h)
        locked = before.copy()
        locked[:, :, 3:5] = current[:, :, 3:5]
        fixed = degrees(locked)[w, idx, target]
        offset = degrees(before)[w, idx, target] - fixed
        return np.c_[
            offset.clip(-60, 60), np.exp(-fixed / 10), np.maximum(offset, 0).clip(0, 45), np.abs(offset).clip(0, 60)
        ]

    early = turns(8, u)
    late = turns(16, u)
    return dict(
        full=np.c_[early, late],
        wrong=np.c_[turns(8, peer), turns(16, peer)],
        old=np.c_[turns(-16, u), turns(-8, u)],
        flat=np.c_[early, late] * 0,
    )


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, r, u, xx, w, y, take, masks = build(z)
    add = extra(z, w)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "wrong", "old", "flat", "sequence"):
            x = np.c_[xx["sequence" if mode == "sequence" else "full"], add.get(mode, add["full"])].astype("f")
            p = np.mean([fit(x, tensor(y), tr[:, w], te[:, w], s, "direct")[take, 4] for s in (321, 322, 323)], 0)
            b[split + "_" + mode] = p
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
