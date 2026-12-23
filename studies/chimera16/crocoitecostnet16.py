"""Explicit projected ally threat and cover for all live players at +32."""

import numpy as np
from crocoitefrontten16 import RAY, ROOT, at, build, degrees, development, fit, g, sample, torch

FILE = ROOT / "crocoitecostnet-reply-local.npz"


def rotate(live):
    idx = np.tile(np.arange(10), (len(live), 1))
    r, p = np.where(live)
    _, start, n = np.unique(2 * r + p // 5, return_index=True, return_counts=True)
    idx[r, p] = p[np.repeat(start, n) + (np.arange(len(r)) - np.repeat(start, n) + 1) % np.repeat(n, n)]
    return idx


def structure(z, a, mode):
    s, live, view = [a[key] for key in ("s", "live", "view")]
    x = at(z, 32)[s]
    with np.load(RAY) as f:
        np.testing.assert_array_equal(s, f["s"])
        rays = f["moves"][:, :, :, int(mode == "reverse")].mean(3)
    line = view.astype(float) if mode == "static" else np.maximum(view, rays)
    slot = np.arange(10)
    ally = (slot[:, None] // 5 == slot // 5) & (slot[:, None] != slot)
    aim = line * np.exp(-degrees(x) / 15) * (x[:, :, 14, None] <= 0)

    def support(mat):
        return np.einsum("ij,bjk->bik", ally.astype(float), mat)

    danger = support(aim.transpose(0, 2, 1))
    cross = support(aim)
    distance = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    close = np.exp(-distance / 600) * live[:, None, :] * ally
    link = np.matmul(close, aim.transpose(0, 2, 1))
    if mode == "wrong":
        idx = rotate(live)
        danger, cross, link = [np.take_along_axis(m, idx[:, None, :], axis=2) for m in (danger, cross, link)]
    metrics = [close.sum(2), close.max(2), live * x[:, :, 5] / 100, live * x[:, :, 7] / 4500]
    for t in (aim * danger, line * danger, aim * cross, aim * link, aim / (1 + cross), aim):
        metrics.extend([t.max(2), t.sum(2)])
    return np.stack(metrics, 2) * live[:, :, None]


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    q, w = a["q"], a["w"]
    s = a["s"][q]
    y = a["y"][:, [6, 7, 0, 1, 2, 3, 4, 8]]
    print(y.sum(0), flush=True)
    bank = dict(s=s, q=q, w=w, y=y)
    for mode in ("full", "static", "reverse", "wrong"):
        bank[mode] = structure(z, a, mode).astype("f")
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "base", "static", "reverse", "wrong", "direct", "mute"):
            if split != "strict" and mode in ("reverse", "mute"):
                continue
            u = bank.get(mode, bank["full"])[q, w]
            x = np.c_[make("none" if mode == "static" else mode), u * (mode != "base")].astype("f")
            t = y if mode != "direct" else y[:, :2]
            bank[split + "_" + mode] = fit(x, t, tr[:, s], te[:, s], 861, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
