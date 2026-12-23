"""Refresh geometry on past shot starts and kills only, using nonnegative offsets."""

import numpy as np
from crocoiteeuclaselumencap16 import data, drift, load, store
from crocoiteonairraw16 import OFF, ROOT
from rippleflash16 import ROOT as FLASH
from rippleflash16 import clock


def bank(d, z):
    parts = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    paths = [name.replace("/", "_") for name in parts]
    assert len(paths) == 83
    archive = np.vstack([np.load(FLASH / (p + ".npy")) for p in paths])
    with np.load(ROOT.parent / "crocoiteonairray-sight-local.npz") as f:
        a = dict(f)
    offsets = np.arange(0, 33, 8)
    poses = []
    n = 0
    for p in paths:
        with np.load(ROOT / (p + ".npz")) as f:
            h = len(f["r"])
            for key in ("r", "t", "i"):
                np.testing.assert_array_equal(f[key], a[key][n : n + h])
            poses.append(f["x"][:, np.searchsorted(OFF, offsets)])
            n += h
    assert n == len(a["r"])

    def form(src, x, off):
        h = np.searchsorted(off, offsets)
        np.testing.assert_array_equal(off[h], offsets)
        key = src["r"][:, None].astype(np.int64) * 10**7 + src["t"][:, None] + offsets
        return dict(
            key=key.ravel(),
            x=x.reshape(-1, 10, 15),
            view=src["view"][:, h].reshape(-1, 10, 10),
            veil=src["veil"][:, h].reshape(-1, 10, 10),
        )

    shot = form(a, np.vstack(poses), a["off"])
    death = form(z, z["x"][:, np.searchsorted(z["off"], offsets), :, :15], z["hs"])
    return shot, death, archive


def pull(bank, target):
    key = bank["key"]
    order = np.argsort(key, kind="stable")
    idx = order[np.searchsorted(key[order], target, "right") - 1]
    return idx, target - key[idx]


def merge(shot, death, archive, r, t, stale=0):
    target = r.astype(np.int64) * 10**7 + t - stale
    i, a = pull(shot, target)
    j, b = pull(death, target)
    update = (a >= 0) & (a < b)
    age = np.where(update, a, b)
    assert (age >= 0).all() and (age <= 320).all()
    out = dict(age=age + stale, shot=update)
    for k in ("x", "view", "veil"):
        val = death[k][j].copy()
        val[update] = shot[k][i[update]]
        out[k] = val
    duration, lag, _, _ = clock(dict(r=r, tick=t - age - stale + 1), archive, 0)
    verified = (duration > 0) & np.isclose(duration, out["x"][:, :, 14], rtol=1e-5, atol=1e-6)
    out["remain"] = np.maximum(duration - lag / 64, 0) * verified
    assert ((target - age) // 10**7 == r).all()
    if stale == 0:
        print(len(r), update.sum(), np.median(b), np.median(age), (age <= 8).sum(), (age == 0).sum())
    return out


def main():
    b, d, v = data()
    _, z, _, _ = load()
    cache = bank(d, z)
    with np.load(drift("clock")) as c:
        q = np.flatnonzero(c["192_live"])
    u = b["s"][q]
    out = {"q": q}
    for tag, r, t in (("pair", v["r"], v["read"]), ("all", z["r"][u], z["t"][u] + 224)):
        for lag in (0, 8, 16, 32):
            s = merge(*cache, r, t, lag)
            if tag == "pair" and not lag:
                assert (s["age"] <= v["lag"]).all()
            for k, x in s.items():
                out[tag + str(lag) + "_" + k] = x
    np.savez(store("snap"), **out)


if __name__ == "__main__":
    main()
