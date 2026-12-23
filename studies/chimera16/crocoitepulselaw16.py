"""Train the ten-player casualty law at +16 through +128.
Record only sufficient summaries for margin, duel and individual scores.
"""

import numpy as np
from crocoitebranchduel16 import BITS, MARGIN, fit
from crocoitepulsenet16 import ROOT, at, design, development, eligible, events, g, sample, tensor, torch

FILE = ROOT / "crocoitepulselaw-law-local.npz"


def outcomes(z):
    use = eligible(z)
    dead = (events(z)("dead", 16, 128) > 0)[use]
    assert not (dead & (at(z, 16)[use, :, 5] <= 0)).any()
    return dead.astype(np.int64) @ (1 << np.arange(10))


def project(p, z, use, code):
    q = np.arange(len(code))
    i, j = z["i"][use], z["j"][use]
    both = np.zeros(len(p))
    for a, b in np.unique(np.c_[i, j], axis=0):
        ids = np.flatnonzero((i == a) & (j == b))
        both[ids] = p[ids] @ (BITS[:, a] * BITS[:, b])
    v = p @ BITS
    damage = v[q, j] - both
    joint = (p * p).sum(1) + 1 - 2 * p[q, code]
    return np.c_[p @ np.eye(11)[MARGIN.astype(int) + 5], v, damage, both, joint]


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    use = eligible(z)
    code = outcomes(z)
    y = tensor(code)
    make = design(z)
    save = {k: z[k][use] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"][use]):
        for mode in (
            "full",
            "independent",
            "silent",
            "nosignal",
            "actor",
            "blind",
            "wrong",
            "flat",
            "stale",
            "older",
            "swap",
            "frozen",
        ):
            if split != "strict" and mode not in ("full", "silent", "actor", "wrong", "stale"):
                continue
            x, e = make(mode)
            p = np.mean(
                [fit(x, e, y, tr, te, seed, "independent" if mode == "independent" else "pair") for seed in (221, 222)],
                0,
            )
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
            save[split + "_" + mode] = project(p, z, use, code)
            print(split, mode, save[split + "_" + mode][:, -1].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
