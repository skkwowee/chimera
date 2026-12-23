"""Exact convolution per site over dead, alive outside and alive inside."""

import numpy as np
from crocoiteeuclasejointnet16 import FILE as NET
from crocoiteeuclasejointteam16 import FILE as TEAM
from crocoiteeuclasejointteam16 import ROOT, outcomes

FILE = ROOT / "crocoiteeuclasejointlaw-local.npz"
DIST = np.array([(i, j) for i in range(6) for j in range(i + 1)])


def convolve(near, alive):
    # Input clock, side, site, player.
    d = np.ones((*near.shape[:-1], 1, 1))
    for i in range(5):
        n = near[..., i, None, None]
        h = alive[..., i, None, None]
        out = np.zeros((*near.shape[:-1], i + 2, i + 2))
        out[..., :-1, :-1] += d * (1 - h)
        out[..., 1:, :-1] += d * (h - n)
        out[..., 1:, 1:] += d * n
        d = out
    p = d[..., DIST[:, 0], DIST[:, 1]]
    assert p.min() >= -1e-9
    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-7)
    return p


def events(p):
    own, near = DIST.T
    labels = outcomes(*np.broadcast_arrays(near[:, None], near[None, :], own[:, None], own[None, :])).astype(float)
    return np.einsum("bsij,bsik,jke->bsie", p, p[:, ::-1], labels, optimize=True).reshape(-1, 9)


def pack(a, site, dead):
    u, k = a["u"], a["k"]
    alive = np.zeros((len(a["q"]), 10))
    alive[k, u] = 1 - np.asarray(dead, float)
    near = np.zeros((*alive.shape, 2))
    near[k, u] = np.take_along_axis(site, a["order"], axis=1)
    near = near.reshape(-1, 2, 5, 2).transpose(0, 1, 3, 2)
    alive = np.broadcast_to(alive.reshape(-1, 2, 1, 5), near.shape)
    return convolve(np.minimum(near, alive), alive)


def forecasts(a, split):
    near = a["near"].astype(float)
    key = split + "_"

    def read(mode):
        return a[key + mode].astype(float)

    def switch(p):
        return np.where(near > 0, 1 - p[:, 2:4], p[:, 2:4])

    p = read("full")
    mean = (p + read("repeat")) / 2
    rates = dict(
        level=(p[:, :2], p[:, 4]),
        flip=(switch(p), p[:, 4]),
        average=(switch(mean), mean[:, 4]),
        frozen=(near, 0),
        survival=(near, p[:, 4]),
        walk=(switch(p), 0),
    )
    for mode in ("still", "wrong", "linear", "solo", "static", "direct"):
        v = read(mode)
        rates[mode] = (switch(v), v[:, 4])
    return rates


def main():
    out = {}
    with np.load(NET) as a, np.load(TEAM) as b:
        for k in ("s", "q", "j"):
            np.testing.assert_array_equal(a[k], b[k])
            out[k] = a[k]
        truth = pack(a, a["future"], a["dead"])
        np.testing.assert_array_equal(events(truth), b["y"][:, :9])
        out["y"] = truth.argmax(-1)
        for split in ("strict", "teams", "maps"):
            for mode, (x, d) in forecasts(a, split).items():
                p = pack(a, x, d)
                if mode == "frozen":
                    np.testing.assert_array_equal(events(p), b["before"])
                out[split + "_" + mode] = p.astype("f")
            print(split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
