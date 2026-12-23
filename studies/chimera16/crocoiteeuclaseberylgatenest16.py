"""Cross-fit head scores on series inside each outer training mask."""

import numpy as np
from crocoiteeuclaseberylgatenet16 import OUT, SEEDS, SPLITS, dataset, fit, torch
from crocoiteeuclaseopalscore16 import load

FILE = OUT / "crocoiteeuclaseberylgatenest-local.npz"
MODES = ("sum", "max")


def main():
    torch.use_deterministic_algorithms(True)
    c = dataset()
    _, _, d, _ = load()
    ids, g = np.unique(d.series.to_numpy()[c["rid"]], return_inverse=True)
    part = (np.random.default_rng(3811).permutation(len(ids)) % 3)[g]
    out = {}
    for split in SPLITS:
        tr = c[split + "_tr"]
        for mode in MODES:
            p = np.zeros((*tr.shape, 4, 2), "f")
            for j in range(3):
                c["inner_tr"] = tr & (part != j)
                c["inner_te"] = tr & (part == j)
                assert c["inner_te"].any(1).all() and c["inner_tr"].any(1).all()
                for seed in SEEDS:
                    p += fit(c, "inner", mode, seed, nested=True) / len(SEEDS)
                print(split, mode, j, flush=True)
            np.testing.assert_array_equal(p.sum((2, 3)) > 0, tr & c["live"].any(1))
            out[split + "_" + mode] = p[tr]
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
