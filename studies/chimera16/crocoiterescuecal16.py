"""Cross-fit low dimensional calibration of single-task predictions.
Calibration trains only on series excluded from first-stage fitting."""

import numpy as np
from crocoiterescuenet16 import FILE as NEST
from crocoiterescuenet16 import ROOT, development, features, fit, g, layout, sample, torch
from crocoiterescuepair16 import pair

FILE = ROOT / "crocoiterescuecal-grid-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    arm = features(z, w, slot, pos, group, xx)
    keep = masks["hidden"]
    s = w[keep]
    make = pair(z, s, slot[keep])
    with np.load(NEST) as f:
        np.testing.assert_array_equal(f["w"], s)
        y = f["y"][:, 2:3]
    series = d.series.to_numpy()[z["r"][s]]
    inner = (
        np.random.default_rng(719).permutation(len(np.unique(series)))[np.unique(series, return_inverse=True)[1]] % 3
    )
    save = dict(w=s, slot=slot[keep])
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        outer = tr[:, s]
        test = te[:, s]
        train = np.concatenate([outer & (inner != j) for j in range(3)])
        valid = np.concatenate([test | (outer & (inner == j)) for j in range(3)])
        assert not (train & valid).any()
        for mode in ("grid", "static", "sequence", "zero"):
            x = arm(mode)[keep]
            if mode in ("grid", "static"):
                x = np.c_[x, make(mode)].astype("f")
            p = np.mean([fit(x, y, train, valid, k) for k in (431, 432, 433)], 0)
            p = p.reshape(3, len(tr), len(s)).sum(0) / np.where(test, 3, 1)
            save[split + "_" + mode] = p.astype("f")
            print(split, mode, p[test].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
