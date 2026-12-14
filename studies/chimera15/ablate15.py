"""Retrain with paired seeds and matched dimensions after changing the history input."""

import torch
from sequence15 import run

MASKS = {
    "trailing": slice(54, 76),
    "social": slice(35, 54),
    "relations": slice(19, 35),
    "xyz": slice(0, 3),
    "engineered": slice(19, 76),
}


def transform(inputs, variant):
    c, x, alive = inputs
    assert x.shape[1:] == (17, 10, 76)
    if variant in MASKS:
        z = x.clone()
        z[..., MASKS[variant]] = 0
    elif variant == "order":
        rng = torch.Generator(device=x.device).manual_seed(11515)
        index = torch.rand(len(x), 16, device=x.device, generator=rng).argsort(1)
        z = x.clone()
        z[:, :16] = x[torch.arange(len(x), device=x.device)[:, None], index]
        assert torch.equal(z[:, -1], x[:, -1])
    elif variant == "relative":
        from relative14 import localize

        c, z = localize(c, x)
    elif variant == "prior":
        c = c.clone()
        c[:, -16:] = 0
        z = x
    else:
        raise ValueError(variant)
    assert torch.isfinite(z).all()
    return c, z, alive


if __name__ == "__main__":
    grid = [
        (17, True, 1, v) for v in ["order", "relative", "trailing", "social", "relations", "xyz", "prior", "engineered"]
    ]
    run(grid, seeds=(315, 415, 515), prefix="drop", table="ablate", transform=transform)
