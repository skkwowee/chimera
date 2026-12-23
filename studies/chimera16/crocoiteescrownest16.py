"""Inner series splits within each outer training set. Estimate selected
alert calibration using only first crossings in inner held series. Separately
factor trade probability through holder death or responder kill."""

import numpy as np
from crocoiteescrownet16 import ROOT, development, g, prepare, sample, torch, train
from crocoiteescrowscore16 import first, read

FILE = ROOT / "crocoiteescrownest-calibration-local.npz"
CUTS = np.array([0.05, 0.10, 0.15, 0.20])


def offset(p, y, penalty=4.0):
    # MAP log odds shift with Gaussian scale 0.5.
    alpha = 0.0
    x = np.log(p.clip(1e-8)) - np.log((1 - p).clip(1e-8))
    for _ in range(12):
        q = 1 / (1 + np.exp(-x - alpha))
        alpha += ((y - q).sum() - penalty * alpha) / ((q * (1 - q)).sum() + penalty)
    return alpha


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = prepare(z)
    fixed = read()
    for key in ("r", "v", "h", "y"):
        np.testing.assert_array_equal(a[key], fixed[key])
    r = a["r"]
    y = a["y"]
    x = design("full")
    series = d.series.to_numpy()[z["r"][r]]
    unique, index = np.unique(series, return_inverse=True)
    group = np.random.default_rng(231).permutation(len(unique))[index] % 3
    save = dict(r=r, v=a["v"], h=a["h"], cuts=CUTS)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        trainmask, test = tr[:, r], te[:, r]
        full = fixed[split + "_full"]
        for j, name in ((4, "loss"), (1, "kill")):
            cond = train(x, y[:, 2:3], trainmask & (y[:, j] > 0), test)[:, 0]
            save[split + "_" + name] = cond * full[:, j]
            print(split, name, save[split + "_" + name].mean(), flush=True)
        pred = np.zeros(trainmask.shape, "f")
        for k in range(3):
            inner = trainmask & (group != k)
            held = trainmask & (group == k)
            assert not (inner & test).any() and not (held & test).any()
            for seed in (918, 919):
                from crocoiteescrownet16 import fit

                pred += 0.5 * fit(x, y, inner, held, seed, True)[:, :, 2]
            print(split, "inner", k, flush=True)
        assert (pred[trainmask] > 0).all() and not pred[test].any()
        shifts = np.zeros((len(CUTS), len(r)), "f")
        sizes = np.zeros_like(shifts)
        for b, mask in enumerate(trainmask):
            for j, cut in enumerate(CUTS):
                ix = first(a, z, pred[b], mask, cut)
                shifts[j, test[b]] = offset(pred[b, ix], y[ix, 2])
                sizes[j, test[b]] = len(ix)
        save[split + "_shift"] = shifts
        save[split + "_size"] = sizes
        print(split, "median", np.median(shifts, axis=1), np.median(sizes, axis=1), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
