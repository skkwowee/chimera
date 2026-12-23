"""Matched projection controls for returning a just-observed death."""

import numpy as np
from crocoiteeuclasecoverfeed16 import ROOT, build, development, fit, g, sample, torch
from crocoiteeuclasecoverproject16 import FILE as PROJECT

FILE = ROOT / "crocoiteeuclasecoverpeek-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    i = a["s"][a["q"][a["row"]]]
    with np.load(PROJECT) as p:
        for k in ("row", "w"):
            np.testing.assert_array_equal(a[k], p[k])
        v = p["x"]
    base = make("full")
    xx = {}
    for ix, key in enumerate(("full", "quick", "back", "responder", "shooter", "slow")):
        xx[key] = np.c_[base, v[:, ix, 1:].reshape(len(i), -1)]
    xx["none"] = np.c_[base, np.zeros((len(i), 24), "f")]
    xx["freeze"] = np.c_[base, np.tile(v[:, 0, 0].reshape(len(i), -1), (1, 3))]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in xx.items():
            a[split + "_" + mode] = fit(x, a["y"], tr[:, i], te[:, i], 1039, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
