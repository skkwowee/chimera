"""Full factorial of explicit shot, step and damage histories.
Use the two endpoints of the cube from clockplayer for exact comparisons."""

import numpy as np
from crocoiteeuclaseclockplayer16 import (
    GRID,
    KIT,
    ROOT,
    SEEDS,
    STATE,
    design,
    development,
    extra,
    g,
    history,
    sample,
    torch,
    train,
)

FILE = ROOT / "crocoiteeuclasecuenet-local.npz"
MODES = ("s", "f", "d", "sf", "sd", "fd", "quiet", "static", "noprior")


def build(h, x, ok, mode):
    v = x.copy()
    w = h.copy()
    keep = "" if mode in ("quiet", "static", "noprior") else mode
    for start, offset in ((0, 0), (41, 14)):
        for k, letter in enumerate("sfd"):
            if letter in keep:
                continue
            if k > 0:
                v[:, :, start + 8 + 3 * k : start + 10 + 3 * k] = 0
            w[:, :, offset + 5 + 3 * k : offset + 8 + 3 * k] = 0
        if mode == "static":
            v[:, :, start + 23 : start + 41] = np.tile(v[:, :, start + 17 : start + 23], (1, 1, 3))
        if mode == "noprior":
            w[:, :, offset : offset + 4] = 0
    y = np.concatenate([v, w], 2)
    y[~ok] = 0
    return y


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    out = {}
    with np.load(GRID) as b, np.load(KIT) as kit, np.load(STATE) as a:
        t, u, ok = b["t"], b["u"], b["live"]
        ix = np.unique(t, return_index=True)[1]
        q, j = b["q"][ix], b["j"][ix]
        i = b["s"][q]
        np.testing.assert_array_equal(b["s"], a["s"])
        hp = (a["hp"][q, j] * np.where(np.arange(10) < 5, 1.0, -1.0) / 100).astype("f")
        x = design(b, kit, "combined")
        h = history(z, b)
        full = np.zeros((len(i), 10, 5, x.shape[2] + h.shape[2]), "f")
        mask = np.zeros(full.shape[:3], bool)
        mask[t, u] = ok
        y = np.zeros((len(i), 10, 20), "f")
        y[t, u, :10] = b["y"][:, [2, 1, 0, 3, 4, 5, 6, 7, 8, 11]]
        y[t, u, 10:] = extra(b, z)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in MODES:
            full[t, u] = build(h, x, ok, mode)
            lab = y.copy()
            if mode in ("quiet",):
                lab[:, :, 10:] = 0
            for seed in SEEDS:
                out[split + "_" + mode + str(seed)] = train(
                    full, lab, mask, hp, tr[:, i], te[:, i], (0.25, 0, 0), seed
                )[t, u]
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
