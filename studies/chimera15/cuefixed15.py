"""Perturb the cue history at scoring time while keeping the learned network fixed."""

import sys

import numpy as np
import torch
from cuememory15 import FRESH, SEEDS, Memory, make, objective
from scene15 import main
from swing15 import DEST, load_forecasts

MODES = ("current", "memory", "peer", "team", "opponent", "zero")


def run(transfer):
    from features14 import development

    _, h, _, _ = development()
    dev, _, _ = load_forecasts()
    marks = np.load(DEST / "observed_local.npy", mmap_mode="r")
    prefix = "fixedtransfer" if transfer else "fixedcue"
    reference = "cuetransfer" if transfer else "cuememory"
    altered = np.full((6, len(dev), len(MODES), 3), np.nan, dtype=np.float32)

    def transform(inputs, mode):
        c, x, alive = inputs
        added = np.concatenate([make(h[ix], marks[ix], mode) for ix in np.array_split(np.arange(len(h)), 80)])
        return c, torch.cat([x, torch.tensor(added, device=x.device)], -1), alive

    @torch.no_grad()
    def score(model, inputs, d, y, train, test, i):
        for start in range(0, len(test), 512):
            ix = test[start : start + 512].copy()
            c, x, alive = (a[ix] for a in inputs)
            for j, key in enumerate(MODES):
                v = x.clone()
                if key == "team":
                    v[..., -4:-2] = 0
                elif key == "opponent":
                    v[..., -2:] = 0
                else:
                    v[..., -8:] = torch.as_tensor(make(h[ix], marks[ix], key), device=x.device)
                altered[i, ix, j] = model(c, v, alive)[0].cpu().numpy()

    main(
        prefix,
        ("response",),
        (*SEEDS, *FRESH),
        extra=objective,
        map_transform=transform,
        exclude_maps=transfer,
        factory=Memory,
        after_fit=score,
    )
    raw = np.load(DEST / f"{prefix}-response.npy")
    np.testing.assert_allclose(raw, np.load(DEST / f"{reference}-response.npy"), atol=1e-6, rtol=0)
    np.testing.assert_allclose(altered.sum(-1), 1, atol=1e-5)
    assert (altered >= 0).all()
    empty = ~marks[: len(dev), ..., 0].any((1, 2))
    for j, key in enumerate(MODES):
        np.testing.assert_allclose(altered[:, empty, j], raw[:, empty], atol=1e-6, rtol=0)
        np.save(DEST / f"{prefix}-{key}.npy", altered[:, :, j])


if __name__ == "__main__":
    run("--maps" in sys.argv)
