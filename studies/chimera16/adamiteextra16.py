"""Adamite. Do recoil, burst and speed state add to current readiness?
Matched input widths and seeds. Wrong permutes only the new channels.
"""

import numpy as np
from adamitenet16 import ROOT, add, equipment, pairs, study, tensor, torch
from adamitenow16 import current, rotate

FILE = ROOT / "adamiteextra-state-local.npz"


def build(inputs, z):
    base = equipment(inputs, z)("ready")
    kit, ammo, wait, s = current(z)
    x = add(pairs(base, kit, ammo), z)
    v = np.stack(
        [
            s[:, :, 1] / 12,
            s[:, :, 2] * 5,
            s[:, :, 5] / 12,
            1 - s[:, :, 7],
            np.exp(-4 * (s[:, :, 0] - s[:, :, 6]).clip(0, 10)),
            ammo <= 3,
            wait / 16,
        ],
        2,
    )
    v = np.nan_to_num(v).clip(0, 1).astype("f")
    a, b = np.indices((5, 5)).reshape(2, -1)
    b += 5
    peer = rotate(z["live"])

    def make(name):
        w = v.copy()
        if name == "wrong":
            w = w[np.arange(len(w))[:, None], peer]
        if name in ("blind", "recoil"):
            w[:, :, 4:] = 0
        if name in ("blind", "timing"):
            w[:, :, :4] = 0
        return torch.cat([x, tensor(np.concatenate([w[:, a], w[:, b]], 2)) * (x[:, :, :1] > 0)], 2)

    return make


if __name__ == "__main__":
    study(FILE, build, ("blind", "full", "wrong", "recoil", "timing"), ("blind", "full"))
