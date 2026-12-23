"""Hold input, output dimension, initialization, and draws fixed while
changing the time resolution of auxiliary labels. Only +32 inputs."""

import numpy as np
from crocoitedenselabel16 import FILE as LABEL
from crocoitepreaimphys16 import ROOT, development, fit, g, prepare, sample, torch

FILE = ROOT / "crocoitedensenet-path-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = prepare(z)
    s = a["s"]
    with np.load(LABEL) as f:
        for k in ("s", "w", "v"):
            np.testing.assert_array_equal(a[k], f[k])
        y = f["dense"]
        sparse = f["sparse"]
    for j in (4, 5, 6, 10, 11, 12):
        np.testing.assert_array_equal(y[:, j], sparse[:, j])
    bank = {k: a[k] for k in ("s", "w", "p", "v", "q", "vacant", "give", "take", "project")}
    bank.update(y=y)
    print(y.sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "sparse", "direct", "rays", "bearing", "team", "source"):
            if split != "strict" and mode in ("team", "source"):
                continue
            x = make("full")
            if mode == "bearing":
                x[:, [10, 11, 23, 24, 32, 38, 68, 69, 77]] = 0
                x[:, 165:183] = 0
            if mode == "rays":
                x[:, 90:137] = 0
            if mode == "source":
                x[:, 42:58] = 0
                x[:, 81:89] = 0
            if mode == "team":
                x[:, 58:90] = 0
            labels = sparse if mode == "sparse" else y
            if mode == "direct":
                labels = y[:, 4:5]
            pred = np.mean([fit(x, labels, tr[:, s], te[:, s], seed, True).sum(0) for seed in (118, 119)], 0)
            bank[split + "_" + mode] = pred
            print(split, mode, pred.mean(0)[:5], flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
