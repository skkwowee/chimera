"""Evaluate projected teammate focus on the same rival and cover on the shooter."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclaselapisnet16 import DATA, OUT, RAY, SEEDS, SPLITS, design, fit, torch
from crocoitefeednet16 import events, sample

FILE = OUT / "crocoiteeuclaselapisteam-local.npz"
MODES = ("zero", "cover", "focus", "both", "back", "wrong", "quiet", "stale", "swap")


def options(b, proj):
    z = sample()
    s = b["s"]
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    perm = rotate(b["alive"])
    i = np.arange(10)[:, None]
    j = (1 - i // 5) * 5 + np.arange(5)
    n = np.arange(len(s))[:, None, None]

    def build(mode):
        end = -40 if mode == "stale" else 0
        fire = count("shot", end - 16, end, clock) > 0
        if mode == "swap":
            fire = np.take_along_axis(fire, perm, 1)
        if mode == "quiet":
            fire[:] = False
        f = proj[:, :, :, int(mode == "back"), :, 1]
        line = proj[:, :, :, int(mode == "back"), :, 0]

        def helpers(target, excluded):
            donor = perm[:, target] if mode == "wrong" else target
            support = 5 * (excluded // 5)[..., None] + np.arange(5)
            alive = b["alive"][n[..., None], support] & (support != excluded[..., None])
            q = (n[..., None], donor[..., None], support % 5)
            best = f[q] * alive[..., None]
            access = line[q] * alive[..., None]
            active = fire[n[..., None], support]
            return np.stack(
                [
                    best[..., 0].max(-1),
                    best[..., 2].max(-1),
                    best.mean(-1).max(-1),
                    (best.mean(-1) * active).max(-1),
                    access.mean(-1).sum(-1) / 4,
                    (access.mean(-1) * active).max(-1),
                ],
                -1,
            )

        focus = helpers(i, j)
        cover = helpers(j, i)
        if mode in ("cover", "zero"):
            focus *= 0
        if mode in ("focus", "zero"):
            cover *= 0
        return np.concatenate([focus, cover], -1).astype("f")

    return {m: build(m) for m in MODES}


def main():
    torch.use_deterministic_algorithms(True)
    with np.load(DATA) as a, np.load(RAY) as r:
        b = dict(a)
        base = design(b, r["projection"], "project")
        features = options(b, r["projection"])
    out = {}
    for split in SPLITS:
        for mode in MODES:
            b["x"] = np.concatenate([base, features[mode]], -1)
            out[split + "_" + mode] = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
