"""Forecast competing shifts, combat and death from the same opening update.
Priority is a sustained shift, then death, then shot or damage, then neither."""

import numpy as np
from crocoitefocusreact16 import ROOT, development, events, fit, g, inputs, opening, prepare, sample, tensor, torch

FILE = ROOT / "crocoitefocusact-activity-local.npz"


def outcomes(z, b, target):
    q, _ = opening(z)
    stop = np.minimum.reduce([np.full(len(q), 320), z["remaining"][q], z["plant"][q] - b["t"] - 1]).astype(int)
    count = events(z)

    def active(k):
        end = np.full(len(z["r"]), 16)
        end[q] = stop
        return count(k, 16, end[:, None])[q] > 0

    dead = active("dead")
    combat = active("shot") | active("take")
    return np.where(target, 0, np.where(dead, 1, np.where(combat, 2, 3)))


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, allowed, target, _, make = prepare(d, z)
    build = inputs(d, z, b, make)
    r, i = np.where(allowed)
    act = outcomes(z, b, target)
    y = tensor((2 * act[r, i]).astype(np.int64))
    xx = {
        mode: build(mode)[r, i].astype("f")
        for mode in ("full", "still", "wrong", "lag", "simple", "mute", "old", "listener", "source", "blind")
    }
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        for mode, x in xx.items():
            if split != "strict" and mode in ("old", "source", "blind"):
                continue
            p = np.mean([fit(x, y, tr[:, r], te[:, r], seed, "multi")[:, :4] for seed in (321, 322, 323)], 0)
            b[split + "_" + mode] = p
            print(split, mode, np.mean(((p - np.eye(4)[act[r, i]]) ** 2).sum(1)), flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
