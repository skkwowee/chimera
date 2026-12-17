"""Separate team readiness from the readiness of the particular players exposed."""

import numpy as np
from firstrike16 import I, J, angles
from history16 import OUT
from orderparts16 import main
from perception16 import channels, peer_index


def builder(h, state, full):
    live = h[:, -1, :, 5] > 0
    kind, ammo, reload = np.load(OUT / "readystate-local.npy").transpose(3, 0, 1, 2)
    valid = live[:, I] & live[:, J]
    info = channels(h, True)
    sight = info["unimpaired"][:, 1, I, J]
    dist, aim = angles(h[:, -1])
    pressure = np.exp(-dist[:, I, J] / 1000) * aim[:, I, J] * valid
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)
    now = ready[:, -1] & live
    changed = now & ~ready[:, -2]
    counts = [
        (z & live).reshape(-1, 2, 5).sum(2) / 5
        for z in (now, changed, reload[:, -1] == 1, kind[:, -1] == 2, kind[:, -1] == 1)
    ]
    base = np.column_stack([full, *counts])
    perm = peer_index(live)

    def aligned(r):
        cols = []
        for z in (pressure * r[:, I], pressure * (~r[:, J]), sight * r[:, I], sight * r[:, I] * (~r[:, J])):
            cols.append(z.reshape(-1, 2, 25).max(2))
        return np.column_stack([base, *cols])

    return dict(counts=base, matched=aligned(now), peer=aligned(np.take_along_axis(now, perm, 1)))


if __name__ == "__main__":
    main(builder, "readyorder")
