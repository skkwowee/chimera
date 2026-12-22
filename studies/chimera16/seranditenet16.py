"""Serandite. How long should we follow a missed shot?
Refit Pectolite's ten-player chain per horizon. Hold incoming injury
supervision fixed at 16 and 64 ticks. Keep short rounds, counting only
events through round end. No endpoint or duration enters the inputs.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from johannsenitenet16 import m
from pectolitegun16 import FILE as PRIOR
from pectolitegun16 import ROOT, development, equipment, fit, g, labels, prepare, tensor, torch

FILE = ROOT / "seranditenet-span-local.npz"
SPAN = (16, 32, 64, 128, 256, 512)


def outcomes(z, h):
    dead = (z["die"] <= h) & z["live"]
    first = np.where(dead.any(1), 1 + np.where(dead, z["die"], 999).argmin(1), 0)
    return first, dead


def bounds(d, z):
    s = d.iloc[z["r"]].reset_index(drop=True)
    end = np.zeros_like(z["t"])
    for (series, demo), ix in s.groupby(["series", "demo"]).indices.items():
        with np.load(m.OUT / "smokecenters_local" / f"{series}_{demo}.npz") as f:
            end[ix] = f["rounds"][s["round"].to_numpy()[ix] - 1, 1]
    left = end - z["t"]
    assert (left >= 0).all()
    assert ((z["die"] == 999) | (z["die"] <= left[:, None])).all()
    return left


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    x = equipment(inputs, z)("ready")
    left = bounds(d, z)
    save = {k: z[k] for k in ("r", "t", "u")}
    for a, b in zip(labels(z), outcomes(z, 64), strict=True):
        np.testing.assert_array_equal(a, b)
    with np.load(PRIOR) as f:
        for k in save:
            np.testing.assert_array_equal(save[k], f[k])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for h in SPAN:
                first, dead = outcomes(z, h)
                target = z["labels"].astype("f")
                target[:, :, 3] = dead
                y = tensor(target)
                p = (
                    f[split + "_ready"]
                    if h == 64
                    else np.mean([fit(x, y, tensor(first), tr, te, seed, "chain") for seed in (761, 762)], 0)
                )
                assert np.isfinite(p).all()
                np.testing.assert_allclose(p[:, :11].sum(1), 1, atol=1e-6)
                save[split + "_" + str(h)] = p
                print(split, h, round(time.monotonic() - start, 2), (left < h).sum(), dead.sum(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
