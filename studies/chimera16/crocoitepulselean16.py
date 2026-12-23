"""Compact +16 graph with explicit quality-of-aim and event controls.
Fresh seeds. Retain current rays and relative aim in every fit except
the timing and slot controls. Omit pre-update traces unless specified.
"""

import numpy as np
from crocoitepulselaw16 import ROOT, design, development, eligible, fit, g, outcomes, project, sample, tensor, torch

FILE = ROOT / "crocoitepulselean-lean-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    use = eligible(z)
    make = design(z)
    code = outcomes(z)
    y = tensor(code)
    save = {k: z[k][use] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"][use]):
        for mode in (
            "lean",
            "flat",
            "stale",
            "wrong",
            "actor",
            "trace",
            "shot",
            "step",
            "nodamage",
            "noflash",
            "coarse",
        ):
            if split != "strict" and mode not in ("lean", "stale", "actor", "flat"):
                continue
            x, e = make(mode if mode in ("stale", "wrong", "actor") else "full")
            if mode != "trace":
                e[:, :, :, 10:] = 0
            if mode != "flat":
                if mode != "shot":
                    x[:, :, [12, 16]] = 0
                if mode != "step":
                    x[:, :, [13, 17]] = 0
            if mode == "nodamage":
                x[:, :, [10, 11, 14, 15]] = 0
            if mode == "noflash":
                # Remove the node indicator. Gated aim still includes flash state.
                x[:, :, 8] = 0
            if mode == "coarse":
                e[:, :, :, 8:10] = 0
            p = np.mean([fit(x, e, y, tr, te, seed, "pair") for seed in (519, 520)], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
            save[split + "_" + mode] = project(p, z, use, code)
            print(split, mode, save[split + "_" + mode][:, -1].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
