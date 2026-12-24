"""Test current cues against stale ones, controlling displacement and approach."""

import numpy as np
from crocoiteeuclaserelaynet16 import SPLITS, fit, inputs, panel, store
from crocoiteeuclaserelayweight16 import OUT
from scipy.special import expit


def earlier(n, a):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, g, v, gun, kind, dmg = f["events"].T
    i, h = a["i"], a["h"]
    key = (100 * n["r"][i].astype(np.int64) + h) * 10**7 + n["tick"][i]

    def flags(m):
        keys = np.sort((100 * r[m].astype(np.int64) + g[m]) * 10**7 + t[m])
        return np.searchsorted(keys, key[:, None] - np.arange(64, -1, -16), "right")

    fire = flags((gun == 1) & (kind == 2) & (g >= 0))
    step = flags((kind == 3) & (g >= 0))
    z = np.stack([np.diff(fire) > 0, np.diff(step) > 0], 2).reshape(len(i), 8)
    np.testing.assert_array_equal(z[:, 4:], a["sound"][:, :4])
    return z


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(store("grid")) as n, np.load(store("pair")) as a, np.load(store("net")) as net:
        i, j, h = a["i"], a["j"], a["h"]
        x = n["x"]
        v = x[i, :, j, 2:5]
        g = x[i, :, h, 2:5]
        dist = np.linalg.norm(v - g, axis=2)
        vel = np.diff(g, axis=1)
        change = np.diff(dist, axis=1)
        speed = np.linalg.norm(vel, axis=2)
        control = np.c_[
            inputs(a)["team"], speed / 50, change / 50, (speed / 50) ** 2, np.abs(vel[:, :, 2]) / 30, (speed < 1) * 1.0
        ]
        flags = earlier(n, a)
        ii = q[n["i"][i]]
        y = net["y"][:, [1, 0]]
        out = {}
        for name, cols in dict(
            move=[],
            old=[0, 1, 2, 3],
            recent=[4, 5, 6, 7],
            both=list(range(8)),
            noStep=[0, 1, 2, 3, 4, 6],
            noGun=[0, 1, 2, 3, 5, 7],
        ).items():
            xx = np.c_[control, flags[:, cols]]
            for split in SPLITS:
                k = split + "_"
                tr = b[k + "tr"][:, ii] & ~a["missing"]
                te = b[k + "te"][:, ii].argmax(0)
                w = fit(xx, y, tr, 400)[te]
                out[k + name] = expit(w[:, :, 0] + np.einsum("ik,ijk->ij", xx, w[:, :, 1:]))
            print(name)
        np.savez(store("time"), **out)


if __name__ == "__main__":
    main()
