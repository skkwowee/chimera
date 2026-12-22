"""Pectolite. Add active weapon family and attack timers at each player's
last sampled pose to the six-horizon model. Rotate all such features
within living teammates as a negative control. Development only.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from crocidolitevalue16 import rotate
from pectolitekit16 import FILE as KIT
from pectolitenet16 import design
from wollastonitenet16 import ROOT, development, fit, g, labels, prepare, tensor, torch

FILE = ROOT / "pectolitegun-chain-local.npz"


def equipment(inputs, z):
    base = design(inputs, z)("six")
    with np.load(KIT) as f:
        ix = np.searchsorted((f["r"] * 10 + f["u"]) * 10**7 + f["t"], (z["r"] * 10 + z["u"]) * 10**7 + z["t"])
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k][ix], z[k])
        kit = f["kit"][ix]
    a, b = np.indices((5, 5)).reshape(2, -1)
    b = b + 5
    alt = kit[np.arange(len(ix))[:, None], rotate(z["live"])]

    def make(name):
        v = (alt if name == "wrong" else kit).copy()
        if name == "blind":
            v.fill(0)
        if name == "family":
            v[:, :, 4:] = 0
        if name == "loaded":
            v[:, :, 5:] = 0
        pair = tensor(np.concatenate([v[:, a], v[:, b]], 2))
        return torch.cat([base[:, :, :66], pair * (base[:, :, :1] > 0)], 2).contiguous()

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = equipment(inputs, z)
    first, dead = labels(z)
    y = tensor(z["labels"].astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("blind", "family", "loaded", "ready", "wrong"):
            if split != "strict" and name in ("wrong", "loaded"):
                continue
            x = make(name)
            p = np.mean([fit(x, y, tensor(first), tr, te, seed, "chain") for seed in (761, 762)], 0)
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :11].sum(1), 1, atol=1e-6)
            save[split + "_" + name] = p
            print(
                split,
                name,
                round(time.monotonic() - start, 2),
                ((p[:, :11] - np.eye(11)[first]) ** 2).sum(1).mean(),
                flush=True,
            )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
