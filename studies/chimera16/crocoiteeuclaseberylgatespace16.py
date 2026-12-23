"""Separate smoke-only obstruction from solid cover. Compare measured motion
and lateral eye-ray clearance, with fixed roster, width and stale controls."""

import numpy as np
from crocoiteeuclaseberylgatenet16 import OUT, SEEDS, SPLITS, dataset, fit, torch
from crocoiteeuclaseberylgateray16 import FILE as RAY

FILE = OUT / "crocoiteeuclaseberylgatespace-local.npz"
MODES = ("pad", "smoke", "occlusion", "old", "both", "reverse", "side", "escape", "actor", "rival", "all", "wrong")


def features(c):
    with np.load(RAY) as f:
        q = dict(f)
    v = q["nowview"]
    s = q["nowveil"]
    old = q["oldview"]
    fog = q["oldveil"]
    live = c["live"]
    blank = np.zeros_like(live)
    base = [s, v, q["flash"], old, fog, old & s, fog & v, s & ~fog]

    def pair(name):
        return [q[name + str(i)] for i in (1, 2)]

    def lateral(name):
        return [q[name + str(i)] | q[name + str(-i)] for i in (1, 2)]

    def fields(mode):
        x = base.copy()
        if mode == "old":
            x = [old, fog] + [blank] * 6
        if mode == "smoke":
            x = [s] + [blank] * 7
        if mode == "pad":
            x = [blank] * 8
        extra = [blank] * 8
        if mode == "both":
            extra[:2] = pair("both")
        if mode == "reverse":
            extra[:2] = [q["both-1"], q["both-2"]]
        if mode == "side":
            extra[:2] = lateral("side")
        if mode == "escape":
            extra[:2] = lateral("escape")
        if mode == "actor":
            extra[:2] = pair("helper")
        if mode == "rival":
            extra[:2] = pair("enemy")
        if mode in ("all", "wrong"):
            extra = pair("both") + lateral("side") + lateral("escape") + pair("helper")
        data = np.stack(x + extra, -1)
        if mode == "wrong":
            rotation = np.broadcast_to(np.arange(4), live.shape)
            for shift in (3, 2, 1):
                choice = (np.arange(4) + shift) % 4
                rotation = np.where(live & live[:, choice], choice, rotation)
            data = data[np.arange(len(data))[:, None], rotation]
        return np.concatenate([c["x_lane"], data * live[..., None]], -1).astype("f")

    for mode in MODES:
        c["x_" + mode] = fields(mode)
    return c


def main():
    torch.use_deterministic_algorithms(True)
    c = features(dataset())
    out = {}
    for mode in MODES:
        for split in SPLITS:
            out[split + "_" + mode] = np.mean([fit(c, split, "max", seed, mode) for seed in SEEDS], 0)
            print(mode, split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
