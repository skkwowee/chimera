"""Match the number of Glance refits to the heterogeneous ensemble."""

import numpy as np
from crocoiteglanceboard16 import ROOT, development, features, fit, g, labels, links, matrices, relations, sample, torch

FILE = ROOT / "crocoiteriposteseeds-paths-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = labels(z, 256)
    s = a["s"]
    mask, aux, design = matrices(z, a)
    x = features(z, s)("full").astype("f")
    player = design("full")
    rel = relations(z, s)("full")
    link = links(z, s)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("729", "1103"):
            v = np.concatenate([player, rel, link("both")], 2)
            a[split + "_" + mode] = fit(x, a, tr[:, s], te[:, s], int(mode), "solo", mask, v, aux)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
