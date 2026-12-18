"""Add subsecond path rays to the existing first-elimination pair model."""

import numpy as np
import torch
from replyedge16 import OUT, I, J, development, fit, folds, labels, load_forecasts, recipes


def main():
    torch.set_num_threads(2)
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    y, _ = labels(h[:, -1, :, 5] > 0)
    mask, models = recipes(h)
    base = models["speed"]
    del models
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[:, :, 0].mean((3, 4), dtype="f")
    base = np.dstack([base, grid, grid * base[:, :, 10, None]])
    valid = torch.as_tensor(mask, device="cuda")
    target = torch.as_tensor(y, dtype=torch.float32, device="cuda")
    old = np.load(OUT / "projectray-local.npy")[:, I, J, 0]
    rays = np.load(OUT / "fineray-local.npy")[:, I, J]
    assert old.shape == rays[:, :, 0].shape
    for split in ("maps", "teams"):
        out = {}
        for key, v in [
            ("half", old),
            ("eighth", rays[:, :, 0]),
            ("reverse", rays[:, :, 1]),
            ("both", np.dstack([old, rays[:, :, 0]])),
        ]:
            z = np.dstack([base, v, v * base[:, :, 10, None]])
            x = torch.as_tensor(z, device="cuda")
            p = np.full((n, 51), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                assert not np.intersect1d(tr, te).size
                if len(te):
                    p[te] = fit(x, valid, target, tr.copy(), te.copy())
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            assert p[:, :50][~mask[:n]].max() < 1e-8
            out[key] = p
            np.savez(OUT / f"fineedge-{split}-local.npz", **out)
            print(split, key, flush=True)


if __name__ == "__main__":
    main()
