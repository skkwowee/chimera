"""Development spectator sight estimates at the two post-injury updates."""

import numpy as np
from crocoiteonsetrays16 import ROOT, cast, development, sample

FILE = ROOT / "crocoitepulserays-update-local.npz"


def refresh(z):
    with np.load(FILE) as f:
        for key in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(z[key], f[key])
        return f["rays"]


def main():
    d = development()[0]
    z = sample()
    rays = np.stack([cast(d, z, h) for h in (8, 16)], 1)
    print(rays.shape, rays.sum((0, 2, 3)))
    np.savez(FILE, **{k: z[k] for k in ("r", "t", "i", "j")}, rays=rays)


if __name__ == "__main__":
    main()
