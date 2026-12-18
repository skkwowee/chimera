"""Predict the first HE damage link using each owner's current and projected grenade."""

import numpy as np
import torch
from burnrace16 import I, J, features, targets, train
from history16 import OUT, development, folds, load_forecasts
from social16 import peer_index


def design(h):
    live, base, models, masks = features(h, 1)
    base = base[:, :, masks[models.index("time")].astype(bool)]
    flight = np.load(OUT / "flight-local.npy")
    path = np.load(OUT / "flightpath-local.npz")
    pos = path["position"]
    line = path["clear"]
    r, e = np.where(flight[:, I, 0] > 0)
    i, j = I[e], J[e]
    left = (105 - flight[r, i, 0]) / 104
    peer = peer_index(h[:, -1, :, 5] > 0)[r, j]
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")

    def pack(z):
        buf = np.zeros((len(h), 50, z.shape[1]), dtype="f")
        buf[r, e] = z
        return buf

    def fields(k, target, move=False):
        body = h[r, -1, target, :3].copy()
        body[:, 2] += 36
        if move:
            speed = (fine[r, -1, target, :2] - fine[r, -2, target, :2]) * 8
            speed *= np.minimum(1, 250 / np.linalg.norm(speed, axis=1).clip(min=1))[:, None]
            body[:, :2] += speed * np.minimum(left * 104 / 64, 0.5)[:, None]
        gap = body - pos[r, i, k]
        dist = np.linalg.norm(gap, axis=1)
        near = np.exp(-dist / 250)
        return pack(np.c_[near, near**2, dist < 350, dist < 500, near * left, abs(gap[:, 2]) < 100])

    x = dict(
        base=base,
        age=pack(np.c_[np.ones(len(r)), left, left**2, flight[r, i, 0] == 1]),
        now=fields(0, j),
        free=fields(1, j),
        bounce=fields(2, j),
        swap=fields(2, peer),
        sight=pack(np.c_[line[r, i, j]]),
        future=fields(2, j, True),
    )
    variants = dict(
        time=[],
        age=["age"],
        now=["age", "now"],
        free=["age", "free"],
        bounce=["age", "bounce"],
        peer=["age", "swap"],
        full=["age", "bounce", "sight", "future"],
    )
    mask = np.stack(
        [
            np.concatenate([np.full(v.shape[-1], k == "base" or k in keys) for k, v in x.items()])
            for keys in variants.values()
        ]
    )
    return live, np.dstack(list(x.values())).astype("f"), list(variants), mask.astype("f")


def main():
    torch.set_num_threads(2)
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    live, x, keys, mask = design(h)
    a, b, c, m = [torch.as_tensor(z, device="cuda") for z in (x, live, targets(1), mask)]
    for split in ("maps", "teams"):
        out = np.full((n, len(keys), 51), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            if len(te):
                out[te] = train(a, b, c, m, tr.copy(), te.copy())
        np.testing.assert_allclose(out.sum(2), 1, atol=1e-6)
        np.savez(OUT / f"flightrace-{split}-local.npz", **{k: out[:, l] for l, k in enumerate(keys)})
        print(split, flush=True)


if __name__ == "__main__":
    main()
