"""Add directed tracking and recent exposure to all 25 duels.
Compare matched zeroed, rotated and tracking-only features. Use the
last three cached poses at 125ms intervals to measure signed yaw
error, angular closing and the target bearing's own motion.
"""

import time

import numpy as np
from crocoitebuynet16 import ROOT, build, development, g, rotate, sample, targets, tensor, torch, train
from crocoiteechonet16 import poses, read, wrap

FILE = ROOT / "crocoiteechokill-track-local.npz"


def design(z):
    base = build(z)("combined")
    off, x = poses(z)
    state = x[:, np.searchsorted(off, [16, 24, 32])]
    row = np.arange(len(x))[:, None]
    a, b = np.indices((5, 5)).reshape(2, -1)
    b += 5
    peer = rotate(z["live"])
    f = read(z)
    p, v = np.where(f["eligible"] & (f["h"][:, None] < 2))
    sound = np.zeros((len(x), 10, 10, 2, 2), "f")
    view = ~(f["wall"][p, v] | f["smoke"][p, v])
    sound[f["row"][p], v, f["u"][p], f["h"][p]] = np.c_[view, np.exp(-f["angle"][p, v] / 0.35)]

    def pair(i, j):
        u = state[row, :, i]
        w = state[row, :, j]
        delta = w[:, :, :, :3] - u[:, :, :, :3]
        yaw = np.rad2deg(np.arctan2(delta[:, :, :, 1], delta[:, :, :, 0]))
        gap = wrap(yaw - u[:, :, :, 3])
        err = np.exp(-abs(gap) / 7)
        aim = wrap(u[:, :, 2, 3] - u[:, :, 1, 3])
        motion = wrap(yaw[:, :, 2] - yaw[:, :, 1])
        closing = abs(gap[:, :, 1]) - abs(gap[:, :, 2])
        return np.concatenate(
            [
                err,
                np.stack(
                    [abs(aim), abs(motion), closing, aim * np.sign(gap[:, :, 2]), motion * np.sign(gap[:, :, 2])], 2
                ).clip(-16, 16)
                / 8,
            ],
            2,
        )

    def make(mode):
        def edge(i, j):
            if mode == "wrong":
                i, j = peer[:, i], peer[:, j]
            tracking = pair(i, j)
            cue = sound[row, i, j].reshape(len(x), 25, 4)
            if mode in ("base", "track"):
                cue *= 0
            if mode == "base":
                tracking *= 0
            return np.concatenate([tracking, cue], 2)

        valid = z["live"][:, a] & z["live"][:, b]
        extra = np.concatenate([edge(a, b), edge(b, a)], 2)
        return torch.cat([base, tensor((extra * valid[:, :, None]).astype("f"))], 2)

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    make = design(z)
    a, b, *_, dead = targets(z)
    y = tensor(np.stack([(z["hurt"] <= 16) & z["live"], (z["hurt"] <= 64) & z["live"], dead], 2).astype("f"))
    save = {k: z[k] for k in ("r", "t", "i", "j")}
    print("rows", len(a), len(np.unique(z["r"])), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("base", "full", "track", "wrong"):
            if split != "strict" and name not in ("base", "full"):
                continue
            x = make(name)
            p = np.mean([train(x, y, tensor(a), tensor(b), tr, te, seed, "split") for seed in (761, 762)], 0)
            np.testing.assert_allclose(p[:, 10:21].sum(1), 1, atol=2e-6)
            assert p[:, :10][~z["live"]].max() < 1e-6
            save[split + "_" + name] = p
            print(split, name, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
