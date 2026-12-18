"""Fold-specific movement distributions for both endpoints of a first-damage forecast."""

import numpy as np
import torch
from competition16 import degrees
from firstrike16 import I, J, fit, labels
from history16 import OUT, development, folds, load_forecasts
from projecthit16 import recipes
from social16 import peer_index


def motion(a, b):
    v = b[..., :2] - a[..., :2]
    speed = np.linalg.norm(v, axis=-1)
    err = np.arctan2(v[..., 1], v[..., 0]) - np.deg2rad(b[..., 3])
    sector = np.floor(((err + np.pi / 8) % (2 * np.pi)) / (np.pi / 4)).astype(int) % 8
    return v, speed, sector + 8 * np.digitize(speed, [10, 40, 80, 110])


def evidence(h):
    v, speed, key = motion(h[:, -4], h[:, -3])
    move = v * np.minimum(2, 250 / speed.clip(min=1))[..., None]
    perp = move[..., [1, 0]].copy()
    perp[..., 0] *= -1
    proto = np.stack([move, (move + perp) * 0.70710678, (move - perp) * 0.70710678, move * 0], 2)
    delta = h[:, -1, :, :2] - h[:, -3, :, :2]
    label = ((proto - delta[:, :, None]) ** 2).sum(3).argmin(2)
    use = (h[:, -4:, :, 5] > 0).all(1) & (speed > 0)
    return key, label, use


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    valid, models = recipes(h)

    def gpu(a):
        return torch.as_tensor(a, device="cuda")

    base = gpu(models["speed"])
    del models
    mask = gpu(valid)
    early = labels(valid, 64)
    targets = {"early": gpu(early), "late": gpu(labels(valid, 192))}
    aim = np.exp(-degrees(h[:, -1])[:, I, J] / 10)
    shield = np.load(OUT / "pastview-local.npz")["smoke"][:, -1, I, J]
    blocked = ~np.load(OUT / "sight-local.npy", mmap_mode="r")[:, -1, I, J].any(-1)
    factors = gpu(np.stack([np.ones_like(aim), aim, shield, blocked], 2).astype("f"))
    grid = gpu(np.load(OUT / "pathgrid-local.npy")[:, :, 0]).float()
    key, label, use = evidence(h)
    now = motion(h[:, -2], h[:, -1])[2]
    peer = peer_index(h[:, -1, :, 5] > 0)
    for split in ("maps", "teams"):
        modes = ("assigned", "swapview", "swaptarget", "swapboth")
        out = {stage: {k: np.full((n, 51), np.nan) for k in modes} for stage in targets}
        for f, _, tr, te in folds(d, split == "maps"):
            counts = np.full((40, 4), 2.0)
            np.add.at(counts, (key[tr][use[tr]], label[tr][use[tr]]), 1)
            prob = (counts / counts.sum(1, keepdims=True))[now][..., [3, 0, 1, 2]]
            np.testing.assert_allclose(prob.sum(2), 1)
            own = gpu(prob.astype("f"))
            other = gpu(np.take_along_axis(prob, peer[..., None], 1).astype("f"))
            for mode, a, b in zip(modes, [own, other, own, other], [own, own, other, other], strict=True):
                vote = (grid * a[:, I, None, :, None] * b[:, J, None, None, :]).sum((-1, -2))
                features = (factors[..., None] * vote[:, :, None]).flatten(2)
                x = torch.cat([base, features], 2)
                for stage, target in targets.items():
                    train = tr if stage == "early" else tr[early[tr, -1] == 1]
                    out[stage][mode][te] = fit(x, mask, target, train.copy(), te.copy())
                del x
            print(split, f, flush=True)
        for stage, z in out.items():
            for p in z.values():
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
                assert p[:, :50][~valid[:n]].max() < 1e-8
            np.savez(OUT / f"pathlearn-{stage}-{split}-local.npz", **z)


if __name__ == "__main__":
    main()
