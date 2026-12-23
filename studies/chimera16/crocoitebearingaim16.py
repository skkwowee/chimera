"""Factorize screened orientation, turning, approach and routes with
fixed player inputs. Rotate either observer facing or enemy association."""

import numpy as np
from crocoitebearingnet16 import (
    CACHE,
    ROOT,
    degrees,
    development,
    features,
    fit,
    g,
    labels,
    matrices,
    relations,
    rotate,
    sample,
    torch,
)

FILE = ROOT / "crocoitebearingaim-factors-local.npz"


def factors(z, s):
    rel = relations(z, s)
    plain = rel("nav")
    rich = rel("mute")
    shift = rich[:, :, 16:24]
    x = z["x"][s, 4]
    old = z["x"][s, 1]
    active = x[:, :, 5] > 0
    mask = active & ~z["view"][s, 3].any(2)
    slot = np.arange(10)
    enemy = (slot[:, None] // 5 != slot // 5) & active[:, None, :]
    peer = rotate(active)
    i = np.arange(len(s))[:, None]
    fake = x.copy()
    fake[:, :, 3:5] = x[i, peer, 3:5]
    past = x.copy()
    past[:, :, 3:5] = old[:, :, 3:5]
    with np.load(CACHE) as f:
        direct = f["direct"]

    def facing(angle):
        return np.exp(-angle / 15) * (x[:, :, 14, None] <= 0)

    def parts(v):
        t = v * enemy * np.exp(-direct / 600)
        return np.stack([t.max(2), t.sum(2)], 2) * mask[:, :, None]

    now = facing(degrees(x))
    np.testing.assert_allclose(parts(now), shift[:, :, 6:], atol=1e-6)
    cases = dict(
        fake=parts(facing(degrees(fake))),
        past=parts(facing(degrees(past))),
        swap=parts(np.take_along_axis(now, peer[:, None, :], axis=2)),
    )

    def design(mode):
        out = plain.copy()
        if mode == "line":
            out[:, :, 8:16] = 0
        if mode == "friends":
            out[:, :, 8:12] = 0
        if mode == "enemy":
            out[:, :, 12:16] = 0
        if mode in ("full", "move"):
            out[:, :, 16:20] = shift[:, :, :4]
        if mode in ("full", "turn"):
            out[:, :, 20:22] = shift[:, :, 4:6]
        if mode in ("full", "face", "line", "friends", "enemy"):
            out[:, :, 22:24] = shift[:, :, 6:8]
        if mode in cases:
            out[:, :, 22:24] = cases[mode]
        return out

    return design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = labels(z, 256)
    s = a["s"]
    mask, aux, design = matrices(z, a)
    x = features(z, s)("full").astype("f")
    player = design("full")
    make = factors(z, s)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("face", "fake", "past", "swap", "move", "turn", "enemy", "friends", "line"):
            if split != "strict" and mode in ("turn", "friends", "enemy", "line"):
                continue
            v = np.concatenate([player, make(mode)], 2)
            a[split + "_" + mode] = fit(x, a, tr[:, s], te[:, s], 368, "solo", mask, v, aux)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
