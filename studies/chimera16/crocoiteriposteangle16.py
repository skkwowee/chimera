"""At +32 freeze only one participant's orientation per candidate,
or add a short within-edge trajectory of pressure and sight changes."""

import numpy as np
from crocoiteriposteupdate16 import ROOT, context, degrees, development, edges, fit, g, sample, targets, torch, update

FILE = ROOT / "crocoiteriposteangle-motion-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = targets(z)
    b, make = update(z, a, 32)
    s = b["s"]
    board = context(z, b)
    base = make("full")
    old = make("frozen")
    p, w = edges()

    def history(j):
        pose = z["x"][s, j]
        look = np.exp(-degrees(pose) / 12) * (pose[:, :, 14, None] <= 0)
        view = z["view"][s, j - 1]
        return np.stack(
            [look[:, p, w], look[:, w, p], view[:, p, w], look[:, p, w] * view[:, p, w], look[:, w, p] * view[:, p, w]],
            2,
        )

    early = history(4)
    mid = history(6)
    late = history(8)
    change = np.concatenate([mid - early, late - mid], 2)
    assert np.allclose(late[:, :, 0], base[:, :, 24])
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "attacker", "victim", "motion", "both"):
            v = base.copy()
            # Hold pooled context fixed. Direct bearing channels alone vary.
            if mode in ("attacker", "both"):
                v[:, :, [24, 26]] = old[:, :, [24, 26]]
            if mode in ("victim", "both"):
                v[:, :, [25, 27]] = old[:, :, [25, 27]]
            v = np.concatenate([v, change * (mode == "motion")], 2).astype("f")
            b[split + "_" + mode] = fit(v, board, b, tr[:, s], te[:, s], 915, "local")
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
