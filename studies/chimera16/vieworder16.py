"""Measure how each side's potential sight lines forecast ordered team losses."""

import numpy as np
from firstrike16 import I, J, angles
from orderparts16 import main
from perception16 import channels
from social16 import peer_index


def builder(h, state, full):
    info = channels(h, True)
    live = h[:, -1, :, 5] > 0
    active = live[:, I] & live[:, J]
    aim = angles(h[:, -1])[1][:, I, J]
    idx = peer_index(live)
    row = np.arange(len(h))[:, None]

    def summaries(v, rotate=False):
        # Rotate viewer histories among live teammates, preserving target coverage.
        if rotate:
            v = np.take_along_axis(v, idx[:, None, :, None], axis=2)
        seen = v[:, 1, I, J] & active
        reverse = v[:, 1, J, I] & active
        earlier = v[:, 0, I, J] & active
        cols = []
        for f in (seen, seen & ~reverse, seen & ~earlier, earlier & ~seen):
            matrix = f.reshape(-1, 2, 5, 5)
            cols.extend([matrix.any(3).sum(2) / 5, matrix.any(2).sum(2) / 5])
        cols.append((aim * seen).reshape(-1, 2, 25).max(2))
        return np.column_stack(cols)

    flash = info["flash"][:, 1].clip(max=2) / 2
    z = flash.reshape(-1, 2, 5)
    base = np.column_stack([full, summaries(info["available"])])
    static = info["available"]
    utility = info["unimpaired"]

    # Model smoke and flash reductions separately from static sight.
    def model(rotate):
        after = summaries(utility, rotate)
        before = summaries(static, rotate)
        smoke = summaries(info["clear"], rotate)
        f = flash[row, idx] if rotate else flash
        incoming = static[:, 1, J, I] & active
        exposure = (incoming * f[:, I]).reshape(-1, 2, 25).max(2)
        return np.column_stack([base, z.max(2), z.mean(2), smoke - before, after - smoke, exposure])

    return dict(static=base, utility=model(False), peer=model(True))


if __name__ == "__main__":
    main(builder, "vieworder")
