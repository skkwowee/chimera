"""Replace one movement vector at a time. Keep player locations, speeds,
recent contact and sideways probes. Refit all heads for each control."""

import numpy as np
from crocoitebreaknet16 import ROOT, SIM, data, development, fit, g, sample, torch
from crocoitebreakpeer16 import FILE as PEER

FILE = ROOT / "crocoitebreakdir-vectors-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = data(z)
    s = a["s"]
    with np.load(PEER) as b, np.load(SIM) as f:
        np.testing.assert_array_equal(s, np.repeat(b["s"], 2))
        np.testing.assert_array_equal(f["move"][:, :, 0], b["move"][:, :, 0])
        moves = b["move"].reshape(len(s), 6, 20)
        for k in ("p", "v"):
            a["peer" + k] = b["peer"][np.arange(len(s)) // 2, a[k]]
    core = design("full")
    np.testing.assert_array_equal(core[:, -20:], moves[:, 0])
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for ix, mode in enumerate(("full", "actor", "observer", "both", "lag", "zero", "joint", "single")):
            if split != "strict" and ix in (5, 6, 7):
                continue
            x = core.copy()
            x[:, -20:] = moves[:, ix if ix < 6 else 0]
            if ix == 6:
                x[:, -20:][:, np.tile([True, True, False, False, False], 4)] = 0
            if ix == 7:
                x[:, -20:][:, 2::5] = 0
            y = a["y"]
            p = np.mean([fit(x, y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (210, 211)], 0)
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0)[:3], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
