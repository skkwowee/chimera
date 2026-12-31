"""Does extrapolated helper movement improve first-hit timing? Development only."""

import numpy as np
from gapcorner16 import paths
from worldpreaim16 import degrees
from worldrelayrace16 import main


def project(d, now, past, helpers, threat, line, cover):
    offsets = np.zeros((len(d), 10, 5, 3, 3), dtype=now.dtype)
    e, a, b, grid = paths(d, now, past, offsets=offsets)
    idx = helpers[e, a] & (b == threat[e])
    row, i, j = e[idx], a[idx], b[idx]
    assert len(row) == helpers.sum()
    ids = e * 100 + a * 10 + b
    rev = np.searchsorted(ids, row * 100 + j * 10 + i)
    assert np.array_equal(ids[rev], row * 100 + j * 10 + i)
    exposed = line[row, i]

    def peak(v):
        out = np.zeros(len(d))
        np.maximum.at(out, row, v)
        return out

    def design(mode):
        cols = []
        for k in (0, 1):
            x = now.copy()
            x[:, :, :3] += offsets[:, :, mode, k]
            ang = degrees(x)
            fwd = grid[idx, mode, k, 2] * np.exp(-ang[row, i, j] / 16)
            back = grid[rev, mode, k, 2] * np.exp(-ang[row, j, i] / 16)
            cols.extend([peak(fwd * ~exposed), peak(fwd * exposed), peak(back), peak(fwd * (1 - back))])
        return np.column_stack(cols)

    forward, reverse, peer, left, right = map(design, range(5))
    lateral = np.maximum(left, right)
    return dict(
        cover=cover,
        path=np.c_[cover, forward],
        reverse=np.c_[cover, reverse],
        peer=np.c_[cover, peer],
        lateral=np.c_[cover, lateral],
    )


if __name__ == "__main__":
    main(project, "worldrelaypath16", "path")
