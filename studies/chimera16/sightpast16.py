"""Reconstruct four seconds of historical potential visibility across all players."""

import numpy as np
from flashstate16 import remaining
from history16 import DEST, OUT, development
from perception16 import channels, frame
from sight16 import main as static
from smokerays16 import check, render


def main():
    check()
    d, h, _, _ = development()
    frames = 9
    static(frames, "sightpast")
    rays = np.load(OUT / "sightpast-local.npy", mmap_mode="r")
    np.testing.assert_array_equal(rays[:, -2:], np.load(OUT / "sight-local.npy"))
    smoke = np.zeros(rays.shape[:-1], bool)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as data:
            smoke[ix] = render(d.iloc[ix], h[ix, -frames:], dict(data))
    obs = np.load(DEST / "observed_local.npy", mmap_mode="r")
    flash = remaining(obs[..., 1])[:, -frames:]
    view = np.stack([frame(h[:, k], obs[:, k, :, 2] > 0)[1] for k in range(-frames, 0)], 1)
    possible = rays.any(-1) & view & ~smoke & (flash[..., None] <= 0)
    info = channels(h, True)
    for x, key in ((possible, "unimpaired"), (flash, "flash"), (view, "view"), (smoke, "smoke")):
        np.testing.assert_array_equal(x[:, -2:], info[key])
    print(possible.sum((0, 2, 3)), flush=True)
    np.savez(OUT / "pastview-local.npz", possible=possible, flash=flash, view=view, smoke=smoke)


if __name__ == "__main__":
    main()
