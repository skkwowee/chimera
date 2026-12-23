"""Different training draws on the same development folds. Compare
joint supervision against dedicated three-way casualty margin training."""

import numpy as np
from crocoitedenseboard16 import ROOT, build, development, fit, g, sample, torch

FILE = ROOT / "crocoitedenseseed-retrain-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make, y = build(z, d)
    s = a["s"]
    bank = dict(s=s, p=a["p"], w=a["w"])
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "bare", "alone", "none", "margin"):
            target = np.eye(3, dtype="f")[a["margin"]] if mode == "margin" else y
            pred = np.mean([fit(make(mode), target, tr[:, s], te[:, s], seed, True).sum(0) for seed in (301, 302)], 0)
            board = pred if mode == "margin" else pred[:, -9:].reshape(-1, 3, 3).sum(2)
            bank[split + "_" + mode] = board / board.sum(1, keepdims=True)
            print(split, mode, board.mean(0), flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
