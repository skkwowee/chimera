"""Fornacite. Separate firearm from other incoming damage records.
Other includes any remaining source. No specific utility is inferred.
"""

import time

import numpy as np
from adamitenet16 import RAYS, align
from carminitecross16 import design
from carminitenet16 import ROOT, development, fit, g, prepare, tensor, torch, truth
from mimetitefocus16 import m

FILE = ROOT / "fornaciteall-burden-local.npz"


def incoming(z, name):
    with np.load(m.OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, hp = f["events"].T
    good = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1) & (kind == 0) & (hp > 0)
    if name == "all":
        good = (dst >= 0) & (kind == 0) & (hp > 0)
    if name == "other":
        good = (dst >= 0) & (kind == 0) & (hp > 0) & ~good
    keys = (100 * r[good].astype(np.int64) + dst[good]) * 10**7 + t[good]
    order = np.argsort(keys)
    at = (100 * z["r"].astype(np.int64)[:, None] + np.arange(10)) * 10**7 + z["t"][:, None]
    keys = keys[order]
    cumulative = np.r_[0, hp[good][order].astype(np.int64).cumsum()]
    start = cumulative[np.searchsorted(keys, at, "right")]
    diff = cumulative[np.searchsorted(keys, at + 128, "right")] - start
    return diff.clip(0, 100) * z["live"]


def damage(z):
    with np.load(RAYS) as f:
        hp = f["pose"][align(f, z), :, 5].clip(0, 100)
    gun = incoming(z, "gun")
    total = incoming(z, "all")
    other = incoming(z, "other")
    np.testing.assert_array_equal(np.minimum(gun + other, 100), total)
    return {
        k: (v / 100).astype("f") for k, v in dict(gun=gun, other=other, all=total, limit=np.minimum(total, hp)).items()
    }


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
        for h in amounts:
            y = tensor(labels(z, amounts[h]))
            for name in ("full",):
                x = make(name)
                p = np.mean([fit(x, y, live, tr, te, s) for s in (131, 132, 133)], 0)
                assert np.isfinite(p).all()
                save[split + "_" + h] = p[:, :, 3].astype("f2")
                print(split, name, h, round(time.monotonic() - start, 2), p[z["live"]].mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
