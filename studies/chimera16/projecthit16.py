"""Compare extrapolated sight, reverse motion and speed on two first-hit horizons."""

import numpy as np
import torch
from competition16 import degrees
from firehit16 import builder
from firstrike16 import I, J, fit, labels
from history16 import OUT, development, folds, load_forecasts


def recipes(h):
    valid, models = builder(h, True)
    base = models["joint"]
    del models
    motion = h[:, -1, :, :2] - h[:, -2, :, :2]
    speed = np.linalg.norm(motion, axis=2) / 125
    axis = h[:, -1, J, :2] - h[:, -1, I, :2]
    axis /= np.linalg.norm(axis, axis=2, keepdims=True).clip(min=1)
    radial = (motion[:, I] * axis).sum(2) / 125
    approach = -(motion[:, J] * axis).sum(2) / 125
    base = np.dstack([base, speed[:, I], speed[:, J], radial, approach, abs(radial), abs(approach)]).astype("f")
    rays = np.load(OUT / "projectray-local.npy")[:, I, J]
    blocked = ~np.load(OUT / "sight-local.npy", mmap_mode="r")[:, -1, I, J].any(-1)
    aim = degrees(h[:, -1])[:, I, J]
    close = np.exp(-aim / 10)
    shield = np.load(OUT / "pastview-local.npz")["smoke"][:, -1, I, J]

    def add(v):
        return np.dstack([base, v, v * blocked[..., None], v * close[..., None], v * shield[..., None]]).astype("f")

    return valid, dict(speed=base, forward=add(rays[:, :, 0]), reverse=add(rays[:, :, 1]))


def main(build=recipes, profile="projecthit"):
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    valid, models = build(h)
    early = labels(valid, 64)
    full = labels(valid, 192)
    mask = torch.as_tensor(valid, device="cuda")
    for stage, target in (("early", early), ("late", full)):
        y = torch.as_tensor(target, device="cuda")
        for split in ("teams", "maps"):
            out = {}
            for mode, z in models.items():
                x = torch.as_tensor(z, device="cuda")
                p = np.full((n, 51), np.nan)
                for _, _, tr, te in folds(d, split == "maps"):
                    if stage == "late":
                        tr = tr[early[tr, -1] == 1]
                    p[te] = fit(x, mask, y, tr.copy(), te.copy())
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
                assert p[:, :50][~valid[:n]].max() < 1e-8
                out[mode] = p
                print(stage, split, mode, flush=True)
            np.savez(OUT / f"{profile}-{stage}-{split}-local.npz", **out)


if __name__ == "__main__":
    main()
