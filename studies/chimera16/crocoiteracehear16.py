"""Listener-source proximity from demo emissions. No actual audio.
Match edge widths across source rotation, stale emissions and zeros."""

import numpy as np
from crocoitepulsenet16 import events, rotate
from crocoiteracelaw16 import (
    ROOT,
    approach,
    at,
    cohort,
    design,
    development,
    eligible,
    fit,
    g,
    inventory,
    sample,
    setup,
    summarize,
    tensor,
    torch,
    truth,
)

FILE = ROOT / "crocoiteracehear-cue-local.npz"


def signals(z, use, a, live):
    count = events(z)
    row = np.arange(len(a))[:, None]
    peer = rotate(live)
    distance = np.linalg.norm(a[:, :, None, :3] - a[:, None, :, :3], axis=3)

    def emit(h):
        return np.stack([count(k, h - 16, h)[use] > 0 for k in ("shot", "step", "take")], 2)

    cur = emit(16)
    old = emit(0)

    def make(mode):
        src = old if mode == "old" else cur
        if mode == "rotate":
            src = src[row, peer]
        weight = np.exp(-distance[:, :, :, None] / np.array([1800, 700, 1000]))
        out = weight * src[:, None]
        if mode == "mute":
            out *= 0
        if mode == "nostep":
            out[:, :, :, 1] = 0
        if mode == "noshot":
            out[:, :, :, 0] = 0
        if mode == "damage":
            out[:, :, :, :2] = 0
        if mode == "flat":
            out = np.broadcast_to(src[:, None], out.shape).copy()
        return tensor(out.astype("f"))

    return make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    use = cohort(z)
    b, _, _, lag = setup(z)
    live, code = truth(z, b, lag)
    kit = inventory(z)
    a = at(z, 16)[use]
    access = approach(d, dict(x=a[:, None].repeat(2, axis=1), r=b["r"], live=live))[:, :, :, 0]
    context = tensor(np.stack([kit[:, :, 0] > 0, kit[:, :, 12] == 3, access.max(2)], 2).astype("f"))
    keep = tensor(np.flatnonzero(use[eligible(z)]))
    x, e = design(z)("silent")
    x, e = x[keep], e[keep]
    x[:, :, 19:22] = context
    make = signals(z, use, a, live)
    y = tensor(code)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        for mode in ("full", "mute", "rotate", "old", "nostep", "noshot", "flat", "damage"):
            if split != "strict" and mode not in ("full", "mute", "rotate"):
                continue
            edges = torch.cat([e, make(mode)], 3)
            p = np.mean([fit(x, edges, y, tr, te, seed, "pair") for seed in (221, 222)], 0)
            b[split + "_" + mode] = summarize(p, live, code)
            print(split, mode, b[split + "_" + mode][:, -1].mean(), flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
