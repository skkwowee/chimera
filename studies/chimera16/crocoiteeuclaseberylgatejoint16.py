"""Test lateral clearance in the original ten-player survival and order model."""

import numpy as np
from crocoiteeuclaseberylgatemap16 import FILE as MAP
from crocoiteeuclaseiolitenet16 import OUT, SEEDS, SPLITS, compile_process, fit, integrate, torch
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasetopazrace16 import inputs
from crocoitefeednet16 import degrees, sample

FILE = OUT / "crocoiteeuclaseberylgatejoint-local.npz"
MODES = ("pad", "self", "ally", "both", "wrong", "smoke")


def fields(b):
    with np.load(MAP) as f:
        side = f["side"]
    z = sample()
    u = z["x"][b["s"], 4]
    n = np.arange(len(u))[:, None, None]
    i = np.arange(10)[:, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    aim = degrees(u)[n, i, j]
    view = z["view"][b["s"], 3][n, i, j]
    fog = z["veil"][b["s"], 3][n, i, j]
    clear = u[:, :, 14, None] <= 0
    live = b["mask"]
    openray = side.any(-1)
    nearby = side[..., 1:3].any(-1)
    reveal = openray & ~view & clear
    current = view & clear
    a = np.exp(-aim / 25)
    # Four helper dimensions measure separate candidate maxima.
    own = np.stack([nearby, openray, reveal, reveal * a], -1)
    mates = 5 * (i // 5) + (i + np.arange(1, 5)) % 5

    def partner(x):
        return x.reshape(len(x), 10, 5)[:, mates].max(2)

    support = np.stack([partner(reveal), partner(reveal * a), partner(current * a), partner(nearby & ~view)], -1)
    sm = np.stack([fog, partner(fog), fog * a, partner(fog * a)], -1)
    wrong = rotate(b["alive"])[n, j] % 5
    o = np.zeros_like(own)
    pred = dict(
        pad=[o, o, o],
        self=[own, o, o],
        ally=[o, support, o],
        both=[own, support, o],
        wrong=[own[n, i, wrong], support[n, i, wrong], o],
        smoke=[own, support, sm],
    )
    return {k: (np.concatenate(v, -1) * live[..., None]).astype("f") for k, v in pred.items()}


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    extras = fields(b)
    x = b.pop("x")
    call = compile_process(rosters=True)
    out = {}
    for mode in MODES:
        b["x"] = np.concatenate([x, extras[mode]], -1)
        for split in SPLITS:
            draws = [fit(b, split, "timed", seed) for seed in SEEDS]
            v, h, p = [np.mean(xs, axis=0) for xs in zip(*draws, strict=True)]
            key = split + "_" + mode
            out[key] = integrate(call, v, b)
            out[key + "_aux"] = p
            out[key + "_rate"] = v
            out[key + "_seq"] = h
            print(mode, split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
