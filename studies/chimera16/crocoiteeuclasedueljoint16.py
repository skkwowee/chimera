"""Joint five-state likelihood and mirrored conditional factorizations.
The two conditional orders swap which player's death is resolved first."""

import numpy as np
from crocoiteeuclaseduelnet16 import ROOT, data, development, g, sample, torch
from crocoitespodumenetree16 import fit

FILE = ROOT / "crocoiteeuclasedueljoint-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = data(z)
    i = a["s"][a["q"][a["t"]]]
    y = a["y"]
    # Existing tree decoder outputs two leaves, two singletons and the null.
    # Resolve any death, then one side dying, then both, then return type.
    target = np.c_[y[:, 1], y[:, 2], y[:, 6] - y[:, 0], y[:, 5] - y[:, 0], 1 - y[:, 0] - y[:, 3]].astype("f")
    assert np.all(target.sum(1) == 1)
    xx = {k: make(k) for k in ("full", "solo", "freeze", "wrong")}
    perm = [0, 1, 3, 2, 4]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*xx.items(), ("repeat", xx["full"]), ("a", xx["full"]), ("b", xx["full"])]:
            tree = mode in ("a", "b")
            lab = target[:, perm] if mode == "b" else target
            p = fit(x, lab, tr[:, i], te[:, i], 1163 if mode == "repeat" else 1153, "tree" if tree else "flat")
            a[split + "_" + mode] = p[:, perm] if mode == "b" else p
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
