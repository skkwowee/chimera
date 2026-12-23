"""Nonlinear direct round outcome controls on updated board state
and the same pair measurements reduced by team."""

import numpy as np
from crocoitebondscore16 import context
from crocoitepursesite16 import ROOT, build, fit, g, objective, torch
from crocoiteriposteupdate16 import targets, update

FILE = ROOT / "crocoiteripostedirect-win-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z, d, a, x, _ = build()
    _, make = objective(z, d, a)
    anchor, edges = update(z, targets(z), 32)
    s = anchor["s"]
    ix = np.searchsorted(a["s"], s)
    np.testing.assert_array_equal(a["s"][ix], s)
    _, pressure, _ = context(z, d, 32, s)
    state = np.c_[pressure, x["both"][ix, x["pressure"].shape[1] :], make("full")[ix]]
    raw = edges("full").reshape(len(s), 2, 25, -1)
    valid = anchor["valid"].reshape(len(s), 2, 25, 1)
    total = (raw * valid).sum(2) / valid.sum(2).clip(1)
    peak = np.where(valid, raw, -1e5).max(2)
    fields = np.c_[total[:, 0] - total[:, 1], peak[:, 0] - peak[:, 1]]
    y = a["win"][ix, None].astype("f")
    bank = dict(s=s, y=y[:, 0])
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("board", "pairs"):
            v = np.c_[state, fields * (mode == "pairs")].astype("f")
            bank[split + "_" + mode] = fit(v, y, tr[:, s], te[:, s], 729, True).sum(0)[:, 0]
        print(split, flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
