"""Fornacite. Forecast gun damage through two, four or eight seconds.
Cap cumulative hit point loss at 100. Decompose by survival through
the matching horizon. Record the conditional and direct survivor
burdens only. Evaluate against the Serandite survival laws.
"""

import time

import numpy as np
from carminitecross16 import design
from carminitenet16 import ROOT, development, fit, g, prepare, tensor, torch, truth
from mimetitefocus16 import m

FILE = ROOT / "fornacitehp-window-local.npz"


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
    for h in (128, 256, 512):
        diff = cumulative[np.searchsorted(keys, at + h, "right")] - start
        val = diff.clip(0, 100) * z["live"]

        out[h] = (val / 100).astype("f")
    return out


def labels(z, amount, h):
    a = truth(z)
    d = (z["die"] <= h) & z["live"]
    a[:, :, 3] = d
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
        for h in (128, 256, 512):
            y = tensor(labels(z, amounts[h], h))
            for name in ("full",):
                x = make(name)
                p = np.mean([fit(x, y, live, tr, te, s) for s in (131, 132, 133)], 0)
                assert np.isfinite(p).all()
                save[split + "_" + name + str(h)] = p[:, :, [1, 3]].astype("f2")
                print(split, name, h, round(time.monotonic() - start, 2), p[z["live"]].mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
