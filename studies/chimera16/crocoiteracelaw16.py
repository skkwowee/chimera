"""Competing elimination before the plant by 12 seconds from the update.
Joint ten-player deaths from a graph with site and C4 information."""

import numpy as np
from crocoitebranchduel16 import BITS, MARGIN, fit
from crocoitemapscore16 import setup
from crocoitemapsitenet16 import approach, cohort, inventory
from crocoitepulsenet16 import ROOT, at, design, development, eligible, g, sample, tensor, torch
from crocoiterolealert16 import k

FILE = ROOT / "crocoiteracelaw-sweep-local.npz"


def truth(z, b, lag):
    dead = k.events()["dead"]
    base = (100 * b["r"][:, None].astype(np.int64) + np.arange(10)) * 10**7
    clock = np.append(dead, 10**17)[np.searchsorted(dead, base)] - base
    delay = clock - b["t"][:, None] - 16
    end = z["remaining"][cohort(z)] - 16
    hit = (delay > 0) & (delay <= 768) & (delay < lag[:, None]) & (delay <= end[:, None])
    live = at(z, 16)[cohort(z), :, 5] > 0
    assert not (hit & ~live).any()
    return live, hit.astype(np.int64) @ (1 << np.arange(10))


def summarize(p, live, code):
    v = p @ BITS
    margin = p @ np.eye(11, dtype="f")[MARGIN.astype(int) + 5]
    joint = np.sum(p * p, 1) + 1 - 2 * p[np.arange(len(code)), code]
    # Marginalize the 32 masks for the opposing team.
    cube = p.reshape(len(p), 32, 32)
    ix = np.arange(len(p))
    masks = live.astype(int).reshape(len(p), 2, 5) @ (1 << np.arange(5))
    clear = np.c_[cube.sum(1)[ix, masks[:, 0]], cube.sum(2)[ix, masks[:, 1]]]
    return np.c_[margin, v, clear, joint]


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
    make = design(z)
    y = tensor(code)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        for mode in ("full", "independent", "plain", "wrong", "silent", "stale", "flat", "swap"):
            if split != "strict" and mode not in ("full", "independent", "wrong", "silent"):
                continue
            x, e = make(mode)
            x, e = x[keep], e[keep]
            if mode != "plain":
                x[:, :, 19:22] = context
            p = np.mean(
                [fit(x, e, y, tr, te, seed, "independent" if mode == "independent" else "pair") for seed in (221, 222)],
                0,
            )
            b[split + "_" + mode] = summarize(p, live, code)
            print(split, mode, b[split + "_" + mode][:, -1].mean(), flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
