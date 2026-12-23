"""Carminite. How many hit points will the survivors lose?
Use recorded opposing gun damage after the query and before the end
of the forecast window. Cap cumulative loss per player at 100.
The shared heads predict fractional loss with soft Bernoulli targets.
"""

import time

import numpy as np
from carminitecross16 import design
from carminitenet16 import ROOT, development, fit, g, prepare, tensor, torch, truth
from mimetitefocus16 import m

FILE = ROOT / "carminitehp-damage-local.npz"


def damage(z):
    with np.load(m.OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, hp = f["events"].T
    good = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1) & (kind == 0) & (hp > 0)
    keys = (100 * r[good].astype(np.int64) + dst[good]) * 10**7 + t[good]
    order = np.argsort(keys)
    at = (100 * z["r"].astype(np.int64)[:, None] + np.arange(10)) * 10**7 + z["t"][:, None]
    keys = keys[order]
    cumulative = np.r_[0, hp[good][order].astype(np.int64).cumsum()]
    start = cumulative[np.searchsorted(keys, at, "right")]
    out = {}
    for h in (16, 64, 128):
        diff = cumulative[np.searchsorted(keys, at + h, "right")] - start
        val = diff.clip(0, 100) * z["live"]
        if h < 128:
            np.testing.assert_array_equal(val > 0, z["labels"][:, :, int(h == 64)])
        out[h] = (val / 100).astype("f")
    return out


def labels(z, amount):
    a = truth(z)
    d = a[:, :, 3]
    out = a.copy()
    out[:, :, 0] = amount
    out[:, :, 1] = amount * (1 - d)
    out[:, :, 2] = amount * d
    return out


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = design(inputs, z)
    live = tensor(z["live"].astype("f"))
    amounts = damage(z)
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for h in (16, 64, 128):
            y = tensor(labels(z, amounts[h]))
            for name in ("full", "base", "wrong") if h == 128 else ("full",):
                x = make(name)
                p = np.mean([fit(x, y, live, tr, te, s) for s in (131, 132, 133)], 0)
                assert np.isfinite(p).all()
                save[split + "_" + name + str(h)] = p.astype("f2")
                print(split, name, h, round(time.monotonic() - start, 2), p[z["live"]].mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
