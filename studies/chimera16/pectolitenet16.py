"""Pectolite. When does the lane open?

Use Wollastonite's first-victim chain, matched width and seeds. Compare
two old horizons (short), the same times corrected for pose age (age),
six projected line indicators (six) and projected relative aim (aim).
Static retains six identical copies of the first estimated line and
alignment, so dimensionality and activation scale are similar. Shuffle
permutes future horizons independently by clock, retaining the start.
Development only. Heading is frozen, aim changes through translation.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from pectoliterays16 import FILE as RAYS
from wollastonitenet16 import ROOT, development, fit, g, labels, prepare, tensor, torch

FILE = ROOT / "pectolitenet-chain-local.npz"


def design(inputs, z):
    with np.load(RAYS) as f:
        ix = np.searchsorted((f["r"] * 10 + f["u"]) * 10**7 + f["t"], (z["r"] * 10 + z["u"]) * 10**7 + z["t"])
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k][ix], z[k])
        rays = f["rays"][ix]
    a, b = np.indices((5, 5)).reshape(2, -1)
    b = b + 5
    raw = inputs["stride"]
    assert raw.shape[-1] == 58
    move = raw[:, :, -4:]
    sight = tensor(np.concatenate([rays[..., 1][:, a, b], rays[..., 1][:, b, a]], 2).astype("f"))
    angle = tensor(np.concatenate([rays[..., 2][:, a, b], rays[..., 2][:, b, a]], 2).astype("f") / 255)
    valid = raw[:, :, :1] > 0
    now = raw[:, :, [33, 40]].repeat_interleave(6, dim=2)
    delta = sight - now
    align = angle * angle

    def make(name):
        v = delta.clone()
        w = align.clone()
        if name in ("short", "age"):
            v.zero_()
            v[:, :, [3, 4, 9, 10]] = move if name == "short" else delta[:, :, [3, 4, 9, 10]]
        if name in ("short", "age", "six"):
            w.zero_()
        if name == "static":
            v = v[:, :, [0, 6]].repeat_interleave(6, dim=2)
            w = w[:, :, [0, 6]].repeat_interleave(6, dim=2)
        if name == "shuffle":
            shuffled = np.argsort(np.random.default_rng(331).random((len(v), 5)), 1) + 1
            order = np.c_[np.zeros(len(v), int), shuffled, np.full(len(v), 6), shuffled + 6]
            index = tensor(order)[:, None, :].expand(-1, 25, -1)
            v, w = v.gather(2, index), w.gather(2, index)
        return torch.cat([raw[:, :, :54], v * valid, w * valid], 2).contiguous()

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = design(inputs, z)
    first, dead = labels(z)
    y = tensor(z["labels"].astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("short", "age", "six", "aim", "static", "shuffle"):
            if split != "strict" and name in ("static", "shuffle", "age"):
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
