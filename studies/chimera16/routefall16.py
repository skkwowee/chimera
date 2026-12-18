"""First opposing elimination after plant, including unresolved windows."""

import numpy as np
import torch
from approachhit16 import inputs
from firstrike16 import I, J, fit
from history16 import OUT, development, folds, load_forecasts


def targets(valid):
    data = np.load(OUT / "outcomes-local.npz")
    t = data["when"]
    t = np.where(t > 0, t, 999)
    first = t.min(1, keepdims=True)
    unique = ((t == first).sum(1, keepdims=True) == 1) & (first <= 320)
    event = valid & unique & (t[:, J] == first) & (data["who"][:, J] == I)
    return np.column_stack([event, ~event.any(1)]).astype("f")


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    ix, valid, variants = inputs(h)
    observed = np.load(OUT / "pastview-local.npz")["possible"][ix, -5:]
    past = observed[:, :, I, J].any(1)
    rev = observed[:, :, J, I].any(1)
    hidden = ~(past | rev)
    base = variants["base"].shape[-1]
    variants["hidden"] = np.dstack([variants["base"], variants["route"][..., base:] * hidden[..., None]])
    mask = torch.as_tensor(valid[ix], device="cuda")
    y = torch.as_tensor(targets(valid)[ix], device="cuda")
    for split in ("maps", "teams"):
        out = {}
        for key, z in variants.items():
            p = np.full(((ix < n).sum(), 51), np.nan)
            f = torch.as_tensor(np.dstack([z, past, rev]), device="cuda")
            for _, _, tr, te in folds(d, split == "maps"):
                a, b = np.flatnonzero(np.isin(ix, tr)), np.flatnonzero(np.isin(ix, te))
                if len(b):
                    p[b] = fit(f, mask, y, a, b)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            assert p[:, :50][~valid[ix[ix < n]]].max() < 1e-8
            out[key] = p
            print(split, key, flush=True)
        np.savez(OUT / f"routefall-{split}-local.npz", **out)


if __name__ == "__main__":
    main()
