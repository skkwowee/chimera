"""Fresh seeds for the reduced model and targeted channel controls.
Keep HP, damage, reported roles and current resources in every ablation.
"""

import numpy as np
from crocoiteroleslim16 import ROOT, design, development, fit, g, sample, sparse, targets, tensor, torch

FILE = ROOT / "crocoiteroleref-lean-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    make = design(z)
    code = targets(z)[0][:, :, 3].astype(np.int64) @ (1 << np.arange(10))
    y = tensor(code)
    save = {k: z[k] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("lean", "actor", "blind", "recent", "wrong", "sound", "raw"):
            if split != "strict" and mode in ("recent", "sound", "raw"):
                continue
            x, e = sparse(make, "minimal")
            if mode == "actor":
                # Suppress sight and alignment outside the reported duel.
                actor = x[:, :, 22] + x[:, :, 23]
                e[:, :, :, 5:] *= (actor[:, :, None] * actor[:, None, :]).unsqueeze(-1)
            elif mode == "blind":
                e[:, :, :, 7:] = 0
            elif mode == "recent":
                e[:, :, :, 7:11] = 0
                e[:, :, :, 13:21] = 0
            elif mode == "wrong":
                # Relabel the entire aim and visibility graph, not just added traces.
                from crocoiteonsetnet16 import rotate

                peer = tensor(rotate(z["live"]).astype(np.int64))
                r = torch.arange(len(code), device="cuda")[:, None, None]
                e[:, :, :, 5:] = e[r, peer[:, :, None], peer[:, None, :], 5:]
            elif mode == "sound":
                raw, _ = make("full")
                x[:, :, 18:20] = raw[:, :, 18:20]
                x[:, :, 36:42] = raw[:, :, 36:42]
            elif mode == "raw":
                raw, _ = make("full")
                x[:, :, 11:18] = raw[:, :, 11:18]
                x[:, :, 24:30] = raw[:, :, 24:30]
            p = np.mean([fit(x, e, y, tr, te, seed, "pair") for seed in (519, 520)], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-5)
            save[split + "_" + mode] = p
            print(split, mode, -np.log(p[np.arange(len(p)), code].clip(1e-12)).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
