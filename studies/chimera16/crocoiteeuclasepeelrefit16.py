"""Two additional matched seeds to isolate the components of weapon and movement state."""

import numpy as np
from crocoiteeuclasefirenet16 import GRID, ROOT, STATE, development, g, sample, torch, train
from crocoiteeuclaseonsetgun16 import KIT, design

FILE = ROOT / "crocoiteeuclasepeelrefit-local.npz"
MODES = ("class", "delay", "recoil", "speed", "direct")


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    out = {}
    with np.load(GRID) as a, np.load(STATE) as b, np.load(KIT) as kit:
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
        inputs = design(a, kit, "combined")
        indices = dict(
            speed=[16],
            recoil=[13],
            delay=[10],
            direct=[],
            **{"class": [8, 9]},
            onlyspeed=[8, 9, 10, 13],
            onlydelay=[8, 9, 13, 16],
        )
        for mode in MODES:
            x[t, u] = inputs
            for col in indices[mode]:
                x[:, :, :, [col, 41 + col]] = 0
            lab = y.copy()
            if mode == "direct":
                lab[:, :, 3:] = 0
            for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
                for seed in (177, 3207):
                    out[split + "_" + mode + str(seed)] = train(
                        x, lab, mask, hp, tr[:, i], te[:, i], (0.25, 0, 0), seed
                    )[t, u]
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
