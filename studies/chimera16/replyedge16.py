"""Competing first credited eliminations and a two-second return window."""

import numpy as np
import torch
from firstrike16 import I, J, fit
from history16 import OUT, development, folds, load_forecasts
from projecthit16 import recipes


def labels(live):
    data = np.load(OUT / "outcomes-local.npz")
    ticks = np.where(data["when"] > 0, data["when"], 999)
    who = data["who"]
    first = ticks.min(1)
    single = (ticks == first[:, None]).sum(1) == 1
    valid = live[:, I] & live[:, J]
    chosen = valid & (who[:, J] == I) & (ticks[:, J] == first[:, None]) & (single & (first <= 192))[:, None]
    assert chosen.sum(1).max() == 1
    delta = ticks[:, I] - first[:, None]
    helper = who[:, I]
    reply = chosen & (delta > 0) & (delta <= 128) & (helper >= 0) & (helper // 5 == J // 5) & (helper != J)
    assert live[np.where(reply)[0], helper[reply]].all()
    return np.c_[chosen, ~chosen.any(1)], reply


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    y, reply = labels(h[:, -1, :, 5] > 0)
    print(y[:n, :50].sum(), reply[:n].sum(), flush=True)
    mask, models = recipes(h)
    base = models["speed"]
    del models
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r").mean((4, 5), dtype="f")
    valid = torch.as_tensor(mask, device="cuda")
    target = torch.as_tensor(y, dtype=torch.float32, device="cuda")
    for split in ("teams", "maps"):
        out = {}
        for key, side in [("state", None), ("grid", 0), ("reverse", 1)]:
            z = base if side is None else np.dstack([base, grid[:, :, side], grid[:, :, side] * base[:, :, 10, None]])
            x = torch.as_tensor(z, device="cuda")
            p = np.full((n, 51), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                assert not np.intersect1d(tr, te).size
                p[te] = fit(x, valid, target, tr.copy(), te.copy())
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            assert p[:, :50][~mask[:n]].max() < 1e-8
            out[key] = p
            print(split, key, flush=True)
        np.savez(OUT / f"replyedge-{split}-local.npz", **out)


if __name__ == "__main__":
    main()
