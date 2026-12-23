"""Intermediate +8 and +24 landmarks, constant 256 tick cutoff."""

import numpy as np
from crocoiteriposteupdate16 import ROOT, context, development, fit, g, sample, targets, torch, update

FILE = ROOT / "crocoiteirisclock-step-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = targets(z)
    bank = {}
    for h in (8, 24):
        b, make = update(z, a, h)
        board = context(z, b)
        s = b["s"]
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("hold", "full", "frozen"):
                if split != "strict" and mode not in ("hold", "full", "frozen"):
                    continue
                if h == 16 and mode in ("silent", "last"):
                    continue
                b[split + "_" + mode] = fit(make(mode), board, b, tr[:, s], te[:, s], 729, "local")
                print(h, split, mode, len(s), flush=True)
        bank.update({str(h) + "_" + k: v for k, v in b.items()})
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
