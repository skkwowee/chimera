"""Separate predicted casualties from their likely sources.
Rank live threats by current estimated alignment and range.
Use future kill events as outcomes only, including unattributed deaths."""

import numpy as np
from crocoiteflashten16 import ROOT, board, degrees, development, fit, g, m, prepare, sample, torch

FILE = ROOT / "crocoitestridethreat-ranked-local.npz"


def ranked(z, a, arm):
    s, h, x, live, rays = board(z)
    q, u = a["q"], a["u"]
    enemy = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    ok = enemy & live[:, :, None] & live[:, None, :]
    line = rays[:, :, :, 0] & ok
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    aim = np.exp(-degrees(x) / 12)
    ready = aim * line * (x[:, :, 14, None] <= 0)
    # Incoming danger is observer by opponent.
    danger = ready.transpose(0, 2, 1)
    weight = danger * 4 + line.transpose(0, 2, 1) + np.exp(-dist / 700)
    order = np.argsort(-np.where(ok, weight, -100), axis=2, kind="stable")[q, u, :5]
    active = ok[q[:, None], u[:, None], order]
    assert active[:, 0].all()
    with np.load(m.OUT / "popfire-local.npz") as f:
        rr, t, src, dst, gun, kind, _ = f["events"].T
    mask = (kind == 1) & (dst >= 0)
    times = (100 * rr[mask].astype(np.int64) + dst[mask]) * 10**7 + t[mask]
    idx = times.argsort()
    clock = (100 * z["r"][s[q]].astype(np.int64) + u) * 10**7 + z["t"][s[q]] + h[q]
    k = np.searchsorted(times[idx], clock + 1)
    killer = np.append(src[mask][idx], -1)[k]
    dead = a["y"][:, 0] > 0
    exact = (order == killer[:, None]) & active & dead[:, None]
    y = np.c_[a["y"], exact, dead & ~exact.any(1)].astype("f")
    np.testing.assert_array_equal(y[:, 7:].sum(1), y[:, 0])
    base = arm("full")
    i = order[:, 0]
    j = order[:, 1]
    previous = z["x"][s, np.searchsorted(z["off"], h - 8)]
    delta = np.linalg.norm(previous[:, :, None, :3] - previous[:, None, :, :3], axis=3) - dist
    support = ready.sum(1)[:, None, :] - ready

    def details(v):
        return np.c_[
            danger[q, u, v],
            ready[q, u, v],
            dist[q, u, v],
            delta[q, u, v],
            aim[q, v, u],
            aim[q, u, v],
            x[q, v, 5],
            x[q, v, 8].clip(0, 30),
            support[q, u, v],
            line[q, v, u],
            rays[q, v, u, 1],
            x[q, v, 14] > 0,
        ]

    top = details(i)
    second = details(j) * active[:, 1:2]

    def make(mode):
        extra = top
        if mode == "wrong":
            extra = np.where(active[:, 1:2], second, top)
        if mode == "none":
            extra = top * 0
        return np.c_[base, extra].astype("f")

    return y, make, i


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    a, arm = prepare(z)
    y, make, i = ranked(z, a, arm)
    s = a["s"][a["q"]]
    out = dict(q=a["q"], u=a["u"], s=a["s"], h=a["h"], y=y, i=i)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "none", "wrong", "direct"):
            x = make(mode)
            target = y if mode != "direct" else y[:, :7]
            p = np.mean([fit(x, target, tr[:, s], te[:, s], seed).sum(0) for seed in (551, 552)], 0)
            out[split + "_" + mode] = p
            print(split, mode, p.mean(0), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
