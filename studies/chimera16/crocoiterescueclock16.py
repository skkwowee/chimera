"""Model time to sampled line and victim survival separately.
Factorization assumes conditional independence. Compare to learning
the joint event directly and ignore all post-update variables in x."""

import numpy as np
from crocoiterescuenet16 import ROOT, WINDOW, development, features, fit, g, layout, sample, targets, timing, torch
from crocoiterescuepair16 import pair

FILE = ROOT / "crocoiterescueclock-factor-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    arm = features(z, w, slot, pos, group, xx)
    keep = masks["hidden"]
    s = w[keep]
    make = pair(z, s, slot[keep])
    y = targets(z, w, slot)[keep]
    with np.load(WINDOW) as f:
        first = f["first"][keep]
    _, death = timing(z)
    steps = np.array([32, 48, 64, 80])
    line = (first[:, None] == steps) & (y[:, 8:9] > 0)
    live = death[s, None] > steps
    np.testing.assert_array_equal((line & live).any(1), y[:, 2])
    label = np.c_[line, live].astype("f")
    save = dict(w=s, slot=slot[keep])
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        train, test = tr[:, s], te[:, s]
        for mode in ("baseline", "grid", "static", "shooter", "zero", "swap", "past", "noduel", "sequence", "still"):
            if split != "strict" and mode not in ("baseline", "grid", "zero", "swap", "static"):
                continue
            x = arm(mode)[keep]
            if mode in ("grid", "static", "shooter"):
                x = np.c_[x, make(mode)].astype("f")

            def ensemble(label, x=x, train=train, test=test):
                return np.mean([fit(x, label, train, test, k).sum(0) for k in (431, 432, 433)], 0)

            p = ensemble(label)
            v = p[:, :4] / p[:, :4].sum(1, keepdims=True).clip(1)
            alive = p[:, 4:]
            direct = ensemble(y[:, 2:3])[:, 0]
            pred = np.c_[direct, (v * alive).sum(1), v.sum(1), v.sum(1) * alive[:, -1], (v * alive[:, ::-1]).sum(1)]
            save[split + "_" + mode] = pred
            print(split, mode, pred.mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
