"""Transfer timing supervision and aim response features to player HP.
Compare identical input widths, hidden units, target widths and seed lists."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoiteeuclasebalancenet16 import STATE, train
from crocoiteeuclaseclockpool16 import GRID, KIT, ROOT, SEEDS, design, development, g, history, labels, sample, torch

FILE = ROOT / "crocoiteeuclaseclockplayer-local.npz"
MODES = ("pad", "history", "timing", "both", "mute", "wrong", "aim", "sound")


def extra(b, z):
    hit, kill = labels(z, b)
    contact = hit.min(1)
    death = kill.min(1)
    early = contact <= 32
    late = (contact > 32) & (contact <= 64)
    cross = (hit <= 64).sum(1) > 1
    split = (hit <= 32).any(1) & ((hit > 32) & (hit <= 64)).any(1)
    last = (death > 32) & (death <= 64)
    turn = b["y"][:, 14] > 0
    alive = b["y"][:, 1] == 0
    return np.c_[
        early, late, cross, split, death <= 32, last, early & alive, late & alive, turn & alive, (contact <= 64) & turn
    ]


def build(h, x, ok, mode):
    v = x.copy()
    w = h.copy()
    if mode in ("pad", "timing"):
        w *= 0
    if mode == "wrong":
        w = np.take_along_axis(w, rotate(ok)[:, :5, None], axis=1)
    for start, offset in ((0, 0), (41, 14)):
        if mode in ("mute", "aim"):
            w[:, :, offset + 5 : offset + 14] = 0
        if mode == "mute":
            v[:, :, start + np.array([11, 12, 14, 15])] = 0
        if mode == "sound":
            w[:, :, offset : offset + 5] = 0
            w[:, :, offset + np.array([7, 10, 13])] = 0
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
            if mode in ("pad", "history"):
                lab[:, :, 10:] = 0
            for seed in SEEDS:
                out[split + "_" + mode + str(seed)] = train(
                    full, lab, mask, hp, tr[:, i], te[:, i], (0.25, 0, 0), seed
                )[t, u]
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
