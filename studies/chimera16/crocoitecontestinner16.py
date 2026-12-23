"""Cross-fit Escrow player risks inside each training partition.
No outer test demo enters a calibrator's training predictions."""

import numpy as np
from crocoiteescrowten16 import FILE as TEN
from crocoiteescrowten16 import ROOT, development, g, prepare, sample, torch
from crocoitereliefprior16 import fit

FILE = ROOT / "crocoitecontestinner-risks-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = prepare(z)
    with np.load(TEN) as f:
        for key, v in a.items():
            np.testing.assert_array_equal(v, f[key])
    r = a["s"][a["q"]]
    series = d.series.to_numpy()[z["r"][r]]
    labels, idx = np.unique(series, return_inverse=True)
    group = np.random.default_rng(638).permutation(len(labels))[idx] % 3
    x = design("full")
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        mask = tr[:, r]
        pred = np.zeros(mask.shape, "f")
        for k in range(3):
            train = mask & (group != k)
            held = mask & (group == k)
            assert not ((train | held) & te[:, r]).any()
            for seed in (918, 919):
                pred += 0.5 * fit(x, a["y"], train, held, seed, True)[:, :, 0]
            print(split, k, pred.mean(), flush=True)
        assert (pred[mask] > 0).all() and not pred[~mask].any()
        a[split] = pred
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
