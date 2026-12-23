"""Is current aim useful after removing noisy movement and sound summaries?
Paired GPU refits retain damage and ten individual states. Compare
relative aim change, sole current aim, raw angles vs visible alignment,
prior or rotated alignment and a compact zero-history variant.
"""

import numpy as np
from crocoiterolenet16 import ROOT, design, development, fit, g, sample, targets, tensor, torch

FILE = ROOT / "crocoiteroleslim-sparse-local.npz"


def sparse(make, mode):
    x, e = make(mode if mode in ("current", "past", "rotate", "blank") else "track")
    # The current frame is repeated in the current-only control.
    x[:, :, 11:18] = 0
    x[:, :, 24:30] = 0
    if mode != "sound":
        x[:, :, 18:20] = 0
        x[:, :, 36:42] = 0
    if mode == "quiet":
        x[:, :, 20:22] = 0
    if mode == "instant":
        e[:, :, :, 7:11] = 0
        e[:, :, :, 13:21] = 0
    if mode == "minimal":
        # No angular location of injury for third parties or raw bearing.
        x[:, :, 30:36] = 0
        e[:, :, :, 2:5] = 0
    if mode == "short":
        # Explicit position-free angular concentration and exposure change.
        e[:, :, :, 13:17] = e[:, :, :, 21:25] - e[:, :, :, 13:17]
        e[:, :, :, 17:21] = e[:, :, :, 21:25] - e[:, :, :, 17:21]
    if mode == "actor":
        # Withhold all added aiming traces outside the injured pair.
        actor = x[:, :, 22] + x[:, :, 23]
        e[:, :, :, 13:] *= (actor[:, :, None] * actor[:, None, :]).unsqueeze(-1)
    return x, e


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    make = design(z)
    code = targets(z)[0][:, :, 3].astype(np.int64) @ (1 << np.arange(10))
    y = tensor(code)
    save = {k: z[k] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in (
            "track",
            "current",
            "past",
            "rotate",
            "blank",
            "actor",
            "sound",
            "short",
            "quiet",
            "instant",
            "minimal",
        ):
            if split != "strict" and mode in ("past", "rotate", "short", "quiet", "instant"):
                continue
            x, e = sparse(make, mode)
            p = np.mean([fit(x, e, y, tr, te, seed, "pair") for seed in (221, 222)], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-5)
            save[split + "_" + mode] = p
            print(split, mode, -np.log(p[np.arange(len(p)), code].clip(1e-12)).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
