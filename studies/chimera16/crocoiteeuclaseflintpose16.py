"""Collect paired development poses at every tick through +128, including the read."""

import numpy as np
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclasevanesector16 import store as vane
from fuseclock16 import rounds
from rippleflash16 import ROOT, clock


def store(k):
    return OUT / ("crocoiteeuclaseflint" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()

    leave = read("leave", vane)
    ix = read("line", vane)["ix"]
    i, j, h = [leave[k][ix] for k in ["i", "j", "h"]]
    r = n["r"][i]
    tick = n["tick"][i]
    ticks = tick[:, None] + np.arange(129)
    archive = np.vstack([np.load(ROOT / f"{t}_{m}.npy") for t, m in d.groupby(["series", "demo"]).indices])
    pose = np.zeros((len(i), 129, 2, 8), "f")
    flash = np.zeros((len(i), 129, 2), bool)
    valid = np.zeros_like(ticks, bool)
    for rnd, start, _, x, _ in rounds(d):
        pos = np.flatnonzero(r == rnd)
        if not len(pos):
            continue
        dt = ticks[pos] - start
        assert dt.min() >= 0
        ok = dt < len(x)
        valid[pos] = ok
        indices = dt.clip(0, len(x) - 1)
        slots = np.c_[j[pos], h[pos]]
        pose[pos] = x[indices[:, :, None], slots[:, None, :]] * ok[:, :, None, None]
        u = np.arange(start, start + len(x))
        duration, age, _, _ = clock(dict(r=np.full(len(x), rnd), tick=u + 1), archive, 0)
        flash[pos] = (duration - age / 64 > 0)[indices[:, :, None], slots[:, None, :]]
    np.testing.assert_allclose(pose[:, 0], n["x"][i[:, None], -1, np.c_[j, h]])
    np.testing.assert_allclose(pose[:, 8:65:8, 0], n["future"][i, :, j])
    print(len(i), valid.sum(), flash.sum())
    np.savez(store("pose"), pose=pose, valid=valid, flash=flash, i=i, j=j, h=h, r=r, tick=tick)


if __name__ == "__main__":
    main()
