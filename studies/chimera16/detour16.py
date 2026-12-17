"""Separate direct distance, navigation detour, historical change and path direction."""

import numpy as np
from firstrike16 import I, J, main
from history16 import OUT
from retrace16 import retrace
from social16 import peer_index


def features(h):
    valid, recipes = retrace(h)
    paths = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")
    p = paths[:, :, I, J]
    z = abs(h[:, -1, I, 2] - h[:, -1, J, 2]) / 300
    base = np.dstack([recipes["base"], np.exp(-p[:, 0, :, 0] / 1000), z.clip(max=3), p[:, 1, :, 2]])

    def extras(v):
        detour = (v[..., 1] - v[..., 0]) / (v[..., 1] + v[..., 0] + 1)
        current = detour[:, 1]
        aim = base[..., 10]
        x = np.dstack([current, current**2, current * aim, current * base[..., 1]])
        old = detour[:, 0]
        history = np.dstack([x, old, (old - current).clip(min=0)])
        extra = (v[:, 1, :, 3] - v[:, 1, :, 1]) / (v[:, 1, :, 3] + v[:, 1, :, 1] + 1)
        return x, history, np.dstack([history, extra, extra * aim, v[:, 1, :, 4]])

    idx = peer_index(h[:, -1, :, 5] > 0)
    shuffled = np.take_along_axis(p, (I * 5 + idx[:, J] % 5)[:, None, :, None], axis=2)
    now, past, directed = extras(p)
    return valid, dict(
        base=base,
        now=np.dstack([base, now]),
        past=np.dstack([base, past]),
        directed=np.dstack([base, directed]),
        rotated=np.dstack([base, extras(shuffled)[2]]),
    )


if __name__ == "__main__":
    main(features, "detour")
