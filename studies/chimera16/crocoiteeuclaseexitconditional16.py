"""Conditional survival under each possible victim, averaged over held victim forecasts.
A multi-kill contributes one training case per victim."""

import numpy as np
from crocoiteeuclaseexitgrid16 import PAIR
from crocoiteeuclaseexitnet16 import GRID, ROOT, development, g, sample, torch, transform
from crocoiteeuclasepathpool16 import connect
from crocoitephenakiteroll16 import fit

FILE = ROOT / "crocoiteeuclaseexitconditional-local.npz"
NAMES = ["exit", "held", "drop", "third", "trade", "loss", "multi", "early"]


def features(a, i, h, mode):
    x = transform(a, "solo" if mode == "duel" else mode)
    focus = x[i, h]
    other = a["live"][i].copy()
    other[np.arange(len(i)), h] = False
    cols = [focus[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 14, 41, 42, 43, 44, 45, 46, 47, 48, 49, 52, 55, 82, 83, 84, 85]]]
    for off in (17, 58):
        v = x[:, :, off : off + 24].reshape(len(x), 5, 4, 6)
        cols.extend([v[i, h, :, 4], v[i, h, :, 1], v[i, h, :, 5].max(1)])
        rest = np.where(other[:, :, None, None], v[i], 0)
        rem = np.c_[rest[:, :, :, 4].max(1), rest[:, :, :, 1].sum(1), rest[:, :, :, 0].sum(1), rest[:, :, :, 3].max(1)]
        if mode == "duel":
            rem *= 0
        cols.append(rem)
    return np.column_stack(cols).astype("f")


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(GRID) as a, np.load(PAIR) as b:
        i, h = np.where(a["live"])
        k, rev, _ = connect(b, a)
        np.testing.assert_array_equal(i, k)
        np.testing.assert_array_equal(a["v"][i, h], b["v"])
        f = a["pair"][i, h, 6] > 0
        y = np.c_[a["y"][:, [8, 9, 10, 11, 6, 2, 7]], a["kill"] <= 32].astype("f")
        yy = y[i]
        r = a["s"][a["q"][i]]
        out = dict(y=y)
        print(len(i), f.sum(), flush=True)
        xx = {mode: features(a, i, h, mode) for mode in ("full", "duel", "freeze", "mute", "stale", "wrong")}
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = b[split + "_full"]
            w = (p[:, 6] + p[rev, 7]).astype(float) / 2
            w /= np.bincount(i, weights=w)[i]

            def pool(v, weight):
                return np.column_stack([np.bincount(i, weights=weight * col) for col in v.T])

            uniform = 1 / np.bincount(i)[i]
            train = tr[:, r] & f
            out[split + "_prior"] = pool((te[:, r].T @ np.stack([yy[l].mean(0) for l in train])), uniform)
            for mode, x in xx.items():
                v = fit(x, yy, train, te[:, r], 1443, True).sum(0)
                out[split + "_" + mode] = pool(v, w)
                if mode == "full":
                    out[split + "_uniform"] = pool(v, uniform)
                    out[split + "_oracle"] = pool(v, f / np.bincount(i, weights=f)[i].clip(1))
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
