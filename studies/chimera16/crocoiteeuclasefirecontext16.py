"""Replace untargeted emission flags with actor, rival and teammate context.
All variants use identical input width and shared random draws."""

import numpy as np
from crocoiteeuclasefirehistory16 import FILE as HISTORY
from crocoiteeuclasefirenet16 import GRID, ROOT, SEEDS, STATE, development, g, sample, torch, train, transform

FILE = ROOT / "crocoiteeuclasefirecontext-local.npz"
MODES = ("age", "burst", "ally", "aim", "give", "pair", "wrong", "stale", "reaction")


def enrich(a, b, mode):
    x = transform(a, "noshot")
    for key, off in (("own", 0), ("rival", 41)):
        v = b[key]
        if mode == "wrong":
            v = np.take_along_axis(v, a["order"][:, :, None], axis=1)
        if mode == "age":
            cols = v[:, :, [9, 10]]
        elif mode == "burst":
            cols = v[:, :, [2, 5]]
        elif mode == "ally":
            cols = v[:, :, [11, 12]]
        elif mode == "aim":
            cols = v[:, :, [13, 14]]
        elif mode == "give":
            cols = v[:, :, [1, 4]]
        elif mode == "stale":
            cols = v[:, :, [3, 6]]
        elif mode == "reaction":
            trigger = b["own" if off else "rival"][:, :, 5] > 0
            cols = v[:, :, [13, 14]] * trigger[:, :, None]
        else:
            cols = v[:, :, [0, 3]]
        x[:, :, off + 8 : off + 10] = 3 * cols
    x[~a["live"]] = 0
    return x


def experiment(history_file, modes, design, dest):
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    out = {}
    with np.load(GRID) as a, np.load(STATE) as b, np.load(history_file) as history:
        t, u = a["t"], a["u"]
        ix = np.unique(t, return_index=True)[1]
        q, j = a["q"][ix], a["j"][ix]
        i = a["s"][q]
        np.testing.assert_array_equal(a["s"], b["s"])
        hp = (b["hp"][q, j] * np.where(np.arange(10) < 5, 1.0, -1.0) / 100).astype("f")
        x = np.zeros((len(q), 10, 5, 86), "f")
        mask = np.zeros(x.shape[:3], bool)
        y = np.zeros((len(q), 10, 10), "f")
        mask[t, u] = a["live"]
        y[t, u] = a["y"][:, [2, 1, 0, 3, 4, 5, 6, 7, 8, 11]]
        for mode in modes:
            x[t, u] = design(a, history, mode)
            lab = y

            for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
                for seed in SEEDS:
                    out[split + "_" + mode + str(seed)] = train(
                        x, lab, mask, hp, tr[:, i], te[:, i], (0.25, 0, 0), seed
                    )[t, u]
                print(split, mode, flush=True)
    np.savez(dest, **out)


if __name__ == "__main__":
    experiment(HISTORY, MODES, enrich, FILE)
