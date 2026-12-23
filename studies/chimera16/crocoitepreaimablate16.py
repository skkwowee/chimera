"""Separate contact prediction from conditional order in the same model.
Ablate targeted bearings, projected geometry and prior pressure blocks."""

import numpy as np
from crocoitepreaimstage16 import ROOT, build, development, fit, g, sample, torch

FILE = ROOT / "crocoitepreaimablate-block-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    s = a["s"]
    cell = a["cell"]
    hit = (cell > 0).astype("f")
    first = a["y"][:, 0]
    y = np.c_[hit, first, np.eye(9)[cell], first].astype("f")
    bank = dict(s=s, w=a["w"], p=a["p"], cell=cell)
    core = make("base")
    # Take observer and opponent each have a 13-column descriptor and
    # six motion columns. The original observer is also in the team block.
    np.testing.assert_allclose(core[:, 11], np.exp(-core[:, 10] / 15), atol=1e-5)
    np.testing.assert_allclose(core[:, 24], np.exp(-core[:, 23] / 15), atol=1e-5)
    np.testing.assert_allclose(core[:, 69], np.exp(-core[:, 68] / 15), atol=1e-5)
    assert core[:, 137:165].sum() == 0
    np.testing.assert_array_equal(core[:, 165:173], a["now"])
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "bearing", "rays", "sources", "team"):
            if split != "strict" and mode in ("sources", "team"):
                continue
            x = core.copy()
            if mode == "bearing":
                x[:, [10, 11, 23, 24, 32, 38, 68, 69, 77]] = 0
                x[:, 165:183] = 0
            if mode == "rays":
                x[:, 90:137] = 0
            if mode == "sources":
                x[:, 42:58] = 0
                x[:, 81:89] = 0
            if mode == "team":
                x[:, 58:90] = 0
            pred = np.mean([fit(x, y, tr[:, s], te[:, s], seed, False).sum(0) for seed in (562, 563)], 0)
            bank[split + "_" + mode] = pred
            print(split, mode, pred.mean(0)[:3], flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
