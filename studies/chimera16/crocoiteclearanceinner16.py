"""Nested calibration of the exact first triple at fixed raw thresholds.
Only score returners for pairs with enough mass to reach the lowest cut."""

import numpy as np
from crocoiteclearanceinputs16 import features
from crocoiteescrownest16 import offset
from crocoitetrionet16 import ROOT, development, fit, g, read, sample, torch
from crocoitetriopeek16 import LINES

FILE = ROOT / "crocoiteclearanceinner-shift-local.npz"
CUTS = np.array([0.10, 0.15, 0.20])


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    a = read()
    d = development()[0]
    with np.load(LINES) as f:
        line = f["out"]
    (s, r, j, pair, slot, legal, allowed, selected), one, two = features(z, a, line)
    x, w = one(line), two(line)
    rr = z["r"][s]
    times = z["t"][s] + a["h"]
    unique, idx = np.unique(d.series.to_numpy()[rr], return_inverse=True)
    group = np.random.default_rng(129).permutation(len(unique))[idx] % 3
    save = dict(s=s, cuts=CUTS)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        mask = tr[:, s]
        test = te[:, s]
        probs = np.zeros(mask.shape, "f")
        names = np.full(mask.shape, -1, "i")
        for k in range(3):
            train = mask & (group != k)
            held = mask & (group == k)
            assert not ((train | held) & test).any()
            starts = fit(x, legal, pair, train, held, 812, separate=True)
            edge = np.zeros((len(train), len(s), 50), "f")
            for l, p in enumerate(starts):
                edge[l, held[l]] = p[:, :50]
            possible = edge[:, r, j] >= CUTS.min()
            assert possible.any(1).all()
            returns = fit(w, allowed, slot[r], train[:, r] & selected, possible, 441, 220, separate=True)
            for l, reply in enumerate(returns):
                take = np.flatnonzero(possible[l])
                rows, cols = r[take], j[take]
                joint = edge[l, rows, cols, None] * reply[:, :4]
                pick = joint.argmax(1)
                val = joint.max(1)
                order = np.lexsort((cols, -val, rows))
                b = order[np.unique(rows[order], return_index=True)[1]]
                probs[l, rows[b]] = val[b]
                names[l, rows[b]] = 4 * cols[b] + pick[b]
            del edge, possible
            print(split, k, flush=True)
        assert not probs[test].any()
        shifts = np.zeros((len(CUTS), len(s)), "f")
        size = np.zeros_like(shifts)
        for l, sel in enumerate(test):
            for c, cut in enumerate(CUTS):
                p = probs[l]
                take = np.flatnonzero(p >= cut)
                order = take[np.lexsort((s[take], -p[take], times[take], rr[take]))]
                b = order[np.unique(rr[order], return_index=True)[1]]
                assert mask[l, b].all()
                exact = (slot[b] < 4) & (names[l, b] == 4 * pair[b] + slot[b])
                shifts[c, sel] = offset(p[b], exact)
                size[c, sel] = len(b)
        save[split + "_shift"] = shifts
        save[split + "_size"] = size
        print(split, np.median(size, axis=1), np.median(shifts, axis=1), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
