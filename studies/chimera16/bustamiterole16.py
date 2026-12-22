"""Bustamite. Where do projected sightlines add casualty information?

Use Field's exact folds and random draws. Focus keeps only projected
changes in the shooter's duels. Else keeps only the other teammates'
duels. Wrong rotates changes across living rivals within each friendly
player's row, preserving how many lines open and close. All arms refit.
Development only.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from bustamitefield16 import ROOT, development, fit, g, prepare, tensor, torch

FILE = ROOT / "bustamiterole-motion-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    x, z = prepare()
    full = x["stride"].cpu().numpy()
    u = z["u"]
    a, b = np.indices((5, 5)).reshape(2, -1)
    actor = (a == u[:, None]) | (b + 5 == u[:, None])
    live = z["live"]
    opp = np.where(u[:, None] < 5, live[:, 5:], live[:, :5])
    rank = opp.cumsum(1) - 1
    perm = np.argsort(~opp, axis=1, kind="stable")[np.arange(len(u))[:, None], (rank - 1) % opp.sum(1, keepdims=True)]
    dest = np.where(u[:, None] < 5, a * 5 + perm[:, b], perm[:, a] * 5 + b)
    wrong = full[np.arange(len(u))[:, None], dest, -4:] * (full[:, :, :1] > 0)
    np.testing.assert_allclose(wrong.sum(1), full[:, :, -4:].sum(1))
    y = tensor(z["labels"].astype("f"))
    w = tensor((z["win"] == (u < 5)).astype("f"))
    save = {k: z[k] for k in ("u", "t", "r")}
    for tag, motion in (
        ("focus", full[:, :, -4:] * actor[:, :, None]),
        ("else", full[:, :, -4:] * (~actor[:, :, None])),
        ("wrong", wrong),
    ):
        v = tensor(np.concatenate([full[:, :, :-4], motion], 2))
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = np.mean([fit(v, y, w, tr, te, seed, True) for seed in (761, 762)], 0)
            save[split + "_" + tag] = p[:, :40]
            print(tag, split, flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
