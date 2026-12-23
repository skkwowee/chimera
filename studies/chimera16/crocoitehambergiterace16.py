"""Competing return kills. At most one of four survivors can kill
the opening killer. Split by response time and compare unlinked risks."""

import numpy as np
from crocoitehambergiteroute16 import FILE as ROUTE
from crocoitehambergiteroute16 import LOCAL, ROOT, development, features, g, sample, torch
from crocoitekyanitenet16 import fit

FILE = ROOT / "crocoitehambergiterace-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(LOCAL) as f, np.load(ROUTE) as b:
        y, make, _ = features(z, f)
        np.testing.assert_array_equal(y, b["y"])
        s = f["s"]
        a = dict(s=s, q=f["q"], u=f["u"])
    target = y[:, [3, 11]].reshape(-1, 4, 2)
    np.testing.assert_array_equal(target.sum(2).ravel(), y[:, 1])
    assert (target.sum((1, 2)) <= 1).all()
    a["y"] = target
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "solo", "binary", "base", "simple", "mute"):
            x = make("solo" if mode in ("binary", "simple") else mode).reshape(len(s), 4, -1)
            label = target.sum(2, keepdims=True) if mode == "simple" else target
            a[split + "_" + mode] = fit(x, label, tr[:, s], te[:, s], 751, mode == "binary")
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
