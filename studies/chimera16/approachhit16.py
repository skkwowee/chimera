"""Forecast first damage in postplant states from projected path exposure."""

import numpy as np
import torch
from firstrike16 import I, J, fit, labels
from history16 import DEST, OUT, development, folds, load_forecasts
from pathhit16 import build
from social16 import peer_index


def inputs(h):
    data = np.load(OUT / "approachray-local.npz")
    ix = data["ix"]
    np.testing.assert_array_equal(ix, np.flatnonzero(h[:, -1, 0, 13] > 0))
    valid, models = build(h)
    base = models["grid"][ix]
    del models
    x = h[ix, -1]
    clock = np.load(DEST / "clock_local.npy")[ix]
    kit = np.load(OUT / "kits-local.npy")[ix, -1]
    peer = peer_index(x[..., 5] > 0)
    a = np.minimum(I, J)
    c = np.maximum(I, J) - 5
    length = data["length"]
    direction = np.broadcast_to((I < 5).astype("f"), base.shape[:2])
    extra = np.stack(
        np.broadcast_arrays(
            clock[:, 0, None] / 40, kit[:, c + 5], length[:, c] / 2000, np.exp(-length[:, c] / 500), direction
        ),
        2,
    )
    core = np.dstack([base, extra]).astype("f")
    variants = {"base": core}
    for name, m in [("route", 0), ("straight", 1), ("swapT", 0), ("swapCT", 0)]:
        u = peer[:, a] if name == "swapT" else a
        v = peer[:, c + 5] - 5 if name == "swapCT" else c
        raw = np.concatenate(
            [data[key][np.arange(len(ix))[:, None], u, v, m] for key in ("rays", "possible", "aim")], 2
        )
        variants[name] = np.dstack([core, raw, raw * direction[..., None]]).astype("f")
    return ix, valid, variants


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    ix, valid, variants = inputs(h)
    mask = torch.as_tensor(valid[ix], device="cuda")
    y = torch.as_tensor(labels(valid, 192)[ix], device="cuda")
    for split in ("maps", "teams"):
        out = {}
        for key, z in variants.items():
            p = np.full(((ix < n).sum(), 51), np.nan)
            f = torch.as_tensor(z, device="cuda")
            for _, _, tr, te in folds(d, split == "maps"):
                train = np.flatnonzero(np.isin(ix, tr))
                test = np.flatnonzero(np.isin(ix, te))
                if len(test):
                    p[test] = fit(f, mask, y, train, test)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            assert p[:, :50][~valid[ix[ix < n]]].max() < 1e-8
            out[key] = p
            print(split, key, flush=True)
        np.savez(OUT / f"approachhit-{split}-local.npz", **out)


if __name__ == "__main__":
    main()
