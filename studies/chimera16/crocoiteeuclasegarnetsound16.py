"""Single-cue controls over exactly the same all-actor death network.
Keep rival identity and distance weights consistent under control changes."""

import numpy as np
from crocoiteeuclaseflankdata16 import FILE as FLANK
from crocoiteeuclaseflankdata16 import OUT, rotate, sample
from crocoiteeuclasegarnetnet16 import DATA, ROOT, SEEDS, SPLITS, fit, torch

FILE = ROOT / "crocoiteeuclasegarnetsound-local.npz"
MODES = ("quiet", "hit", "nostep", "noshot", "wrong", "old")


def main():
    torch.use_deterministic_algorithms(True)
    with np.load(DATA) as a:
        b = dict(a)
    z = sample()
    s = b["s"]
    x = b["x"]
    with np.load(OUT / "demosound-local.npz") as f:
        available = f["available"][z["r"][s]].astype(bool)
    with np.load(FLANK) as f:
        fresh = f["fresh"]
        past = f["stale"]
    order = rotate(b["alive"])

    def columns(source):
        p = np.arange(10)
        v = (1 - p[:, None] // 5) * 5 + np.arange(5)
        rival = source[:, v, 0]
        own = source[:, :, None, 0]
        dist = 300 * np.expm1(x[:, :, :, 2])
        return np.stack([rival, own * np.exp(-dist / 1000)], 3) * b["mask"][:, :, :, None]

    np.testing.assert_allclose(x[:, :, :, [30, 34]], columns(fresh), atol=1e-6)
    wrong = columns(fresh[np.arange(len(s))[:, None], order])
    old = columns(past)
    out = dict(available=available)
    print("sound", available.sum(), flush=True)
    for split in SPLITS:
        for mode in MODES:
            v = x.copy()
            if mode == "quiet":
                v[:, :, :, 30:38] = 0
            if mode == "hit":
                v[:, :, :, [30, 31, 34, 35]] = 0
            if mode == "nostep":
                v[:, :, :, [30, 34]] = 0
            if mode == "noshot":
                v[:, :, :, [31, 35]] = 0
            if mode == "wrong":
                v[:, :, :, [30, 34]] = wrong
            if mode == "old":
                v[:, :, :, [30, 34]] = old
            out[split + "_" + mode] = np.mean([fit(dict(b, x=v), split, "neural", seed) for seed in SEEDS], axis=0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
