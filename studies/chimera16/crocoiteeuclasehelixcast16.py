"""Test motion sign, projected opponent identity and cue interactions.
Auxiliary views use the same feature width and random draws."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoiteeuclasehelixnet16 import DATA, ROOT, SEEDS, SPLITS, fit, torch
from crocoiteeuclasehelixray16 import FILE as RAY

FILE = ROOT / "crocoiteeuclasehelixcast-local.npz"
MODES = ("pad", "project", "back", "rotate", "still", "nostep", "noshot", "quiet")


def design(b, projection, mode):
    x = b["x"].copy()
    extra = projection[:, :, :, int(mode == "back")].copy()
    if mode == "pad":
        extra *= 0
    if mode == "still":
        # Current lines and focus repeated at all horizons.
        line = x[:, :, :, 10]
        extra[:, :, :, :, 0] = (line * (1 - x[:, :, :, 20]))[:, :, :, None]
        extra[:, :, :, :, 1] = x[:, :, :, 9, None]
        # Access in the reverse direction comes from that rival's own row.
        q, u, k = np.where(b["mask"])
        v = 5 * (1 - u // 5) + k
        extra[q, u, k, :, 2] = extra[q, v, u % 5, :, 0]
        extra[q, u, k, :, 3] = extra[q, v, u % 5, :, 1]
    if mode == "rotate":
        order = rotate(b["mask"].reshape(-1, 5))[:, :5].reshape(b["mask"].shape)
        extra = np.take_along_axis(extra, order[:, :, :, None, None], axis=2)
    if mode in ("nostep", "quiet"):
        x[:, :, :, [30, 34]] = 0
    if mode in ("noshot", "quiet"):
        x[:, :, :, [31, 35]] = 0
    assert not extra[~b["mask"]].any()
    return np.concatenate([x, extra.reshape(*x.shape[:3], 12)], 3)


def main():
    torch.use_deterministic_algorithms(True)
    with np.load(DATA) as a, np.load(RAY) as r:
        b = dict(a)
        np.testing.assert_array_equal(b["s"], r["s"])
        projection = r["projection"]
    out = {}
    for split in SPLITS:
        for mode in MODES:
            x = design(b, projection, mode)
            out[split + "_" + mode] = np.mean([fit(dict(b, x=x), split, "clock", seed) for seed in SEEDS], axis=0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
