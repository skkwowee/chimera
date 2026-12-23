"""Keep architecture and seed fixed. Vary the event deadline and
compare board and personal-history forecasts at the same decision."""

import numpy as np
from crocoiteglanceboard16 import ROOT, development, features, fit, g, labels, links, matrices, relations, sample, torch

FILE = ROOT / "crocoiteglanceclock-horizons-local.npz"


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
    bank = dict(s=s)
    for h in (128, 512):
        a = labels(z, h)
        np.testing.assert_array_equal(s, a["s"])
        bank[str(h) + "_path"] = a["path"]
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("both", "base"):
                v = np.concatenate([player, rel, link(mode)], 2)
                bank[str(h) + "_" + split + "_" + mode] = fit(x, a, tr[:, s], te[:, s], 368, "solo", mask, v, aux)
            print(h, split, flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
