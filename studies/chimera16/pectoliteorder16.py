"""Pectolite. Do the exact times of projected openings matter?
Match equipment, model, seeds and scale. Refit with shuffled future
rays, the fraction open repeated, or just two horizons after the pose.
Use ready forecasts from pectolitegun as the ordered reference.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from pectolitegun16 import FILE as REF
from pectolitegun16 import ROOT, development, equipment, fit, g, labels, prepare, tensor, torch

FILE = ROOT / "pectoliteorder-clock-local.npz"


def controls(inputs, z):
    base = equipment(inputs, z)("ready")
    v = base[:, :, 54:66].reshape(len(base), 25, 2, 6)
    shuffled = np.argsort(np.random.default_rng(331).random((len(v), 5)), 1) + 1
    index = tensor(np.c_[np.zeros(len(v), int), shuffled])[:, None, None, :].expand_as(v)

    def make(name):
        x = base.clone()
        path = x[:, :, 54:66].view_as(v)
        if name == "shuffle":
            path.copy_(v.gather(3, index))
        if name == "mean":
            path[:, :, :, 1:] = v[:, :, :, 1:].mean(3, keepdim=True)
        if name == "short":
            path.zero_()
            x[:, :, [57, 58, 63, 64]] = inputs["stride"][:, :, -4:] * (base[:, :, :1] > 0)
        return x

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = controls(inputs, z)
    first, dead = labels(z)
    y = tensor(z["labels"].astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        with np.load(REF) as f:
            for k in ("r", "t", "u"):
                np.testing.assert_array_equal(z[k], f[k])
            save[split + "_ready"] = f[split + "_ready"]
        for name in ("short", "shuffle", "mean"):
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
