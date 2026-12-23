"""Fit feed-time prices and evaluate on the unchanged +32 subset."""

import numpy as np
from crocoitecoralfeed16 import FILE as FEED
from crocoitejasperprice16 import PRIOR, ROOT, ROUTE, development, fields, g, run, sample, torch
from crocoitejasperrace16 import inputs

FILE = ROOT / "crocoitecoralprice-early-local.npz"


def design(z, f, mode):
    d = f["dist"]
    proxy = dict(f)
    proxy["dist"] = np.concatenate([d[:, :10], d], 1)
    x = z["x"][f["s"], 4]
    local = dict(x=np.broadcast_to(x[:, None], (len(x), 9, 10, x.shape[2])))
    proxy["s"] = np.arange(len(x))
    v = inputs(local, proxy, "wrong" if mode == "wrong" else "still")
    block = v[:, :28].reshape(len(v), 2, 14)
    if mode == "near":
        block[:, 1] = 0
    if mode == "far":
        block[:, 0] = 0
    if mode == "drop":
        v *= (f["drop"][:, 0] > 0)[:, None]
    if mode == "held":
        v *= f["held"][:, :, 0].any(1)[:, None]
    if mode == "sortless":
        a, b = block[:, 0].copy(), block[:, 1].copy()
        block[:, 0] = a + b
        block[:, 1] = abs(a - b)
    if mode == "base":
        v *= 0
    return np.c_[f["state"], v]


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(FEED) as f, np.load(ROUTE) as sub, np.load(PRIOR) as bank:
        s = f["s"]
        ix = sub["ix"]
        np.testing.assert_array_equal(s[ix], bank["s"])
        np.testing.assert_allclose(f["state"][ix], sub["state"])
        delta, terminal = fields(f)
        out = dict(s=s[ix])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            mass = np.zeros_like(f["t"], dtype=float)
            mass[ix] = bank[split]
            for mode in ("base", "full", "wrong", "near", "far", "drop", "held", "sortless"):
                state = design(z, f, mode)
                result = run(
                    state, delta, f["y"][:, 3:], f["path"], tr[:, s], te[:, s], mass, terminal, mode in ("base", "full")
                )
                out[split + "_" + mode] = result[ix, 0]
                if mode in ("base", "full"):
                    out[split + "_" + mode + "direct"] = result[ix, 3]
                    out[split + "_" + mode + "plant"] = result[ix, 2]
                if mode == "base":
                    print("base gap", abs(result[ix, 0] - bank[split + "_win"]).max(), flush=True)
            print(split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
