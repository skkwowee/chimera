"""Test joint local ray grids with held-series logistic refits."""

import numpy as np
import pandas as pd
from crocoitepivotscore16 import fit, m, score, units
from crocoiterescuegrid16 import AXIS, FILE
from crocoiterescuenet16 import NAMES, at, development, features, g, layout, sample, targets


def pair(z, w, slot):
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["w"], w)
        np.testing.assert_array_equal(f["slot"], slot)
        grid = f["grid"].astype(float)

    def direction(j):
        delta = at(z, 16)[w, j, :3] - at(z, 0)[w, j, :3]
        delta[:, 2] = 0
        return delta @ AXIS.T / np.linalg.norm(delta, axis=1, keepdims=True).clip(16)

    a = direction(slot)
    b = direction(z["i"][w])

    def make(mode):
        enemy = grid[:, :, 0, 1:]
        both = grid[:, :, 1:, 1:]
        if mode == "shooter":
            both = both * 0
        if mode == "joint":
            enemy = enemy * 0
        x = a if mode != "reverse" else -a
        y = b if mode != "reverse" else -b
        if mode == "static":
            x, y = x * 0, y * 0
        mass = both.mean((2, 3))
        weighted = np.einsum("nrij,ni,nj->nr", both, 1 + x, 1 + y) / 64
        data = np.c_[enemy.mean(2), enemy.any(2), (enemy * y[:, None, :]).mean(2), mass, both.any((2, 3)), weighted]
        if mode == "none":
            data *= 0
        return data

    return make


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    keep = masks["hidden"]
    select = np.searchsorted(np.flatnonzero(keep), take)
    base = features(z, w, slot, pos, group, xx)("full")[keep]
    make = pair(z, w[keep], slot[keep])
    cols = [2, 3, 8, 7, 1]
    y = targets(z, w, slot)[keep][:, cols]
    rows = []
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        cv = tr[:, w[keep]], te[:, w[keep]]
        loss = {}
        for mode in ("full", "none", "shooter", "joint", "reverse", "static"):
            x = np.c_[base, make(mode)]
            pred = np.column_stack([fit(x, v, cv)[select] for v in y.T])
            loss[mode] = (pred - y[select]) ** 2
        score(rows, d, units(b, r, dict(all=u >= 0)), split, "grid", loss, [NAMES[j] for j in cols], "full")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterescuepair.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
