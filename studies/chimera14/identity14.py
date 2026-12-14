"""Controlled development refits to test player history and roster continuity."""

import numpy as np
import torch
from activity14 import activity_inputs
from joint14 import main

STAGES = (2, 3, 5, 8, 12)
RECIPES = {
    "now": dict(kind="joint", exponent=1.0, frames=1),
    "outcome": dict(kind="pool", exponent=1.0, frames=5, rank_weight=0.2),
    "direction": dict(kind="joint", exponent=0.5, direction_weight=0.65, aux_weight=0.1),
}


def transform(x, mode):
    assert x.shape[-2:] == (10, 76)
    if mode == "static":
        # Preserve current state, pair geometry and proximity statistics based on current observations.
        last = x[:, -1:].clone()
        last[..., 15:19] = 0
        last[..., 35] = 0
        for start in [36, 45]:
            for offset in [1, 5, 6, 7]:
                last[..., start + offset] = 0
        last[..., 54:] = 0
        return last.expand_as(x)
    if mode == "average":
        view = x.reshape(*x.shape[:2], 2, 5, -1)
        live = view[..., 14:15]
        mean = (view * live).sum(3, keepdim=True) / live.sum(3, keepdim=True).clamp_min(1)
        return (live * mean).reshape_as(x)
    if mode == "shuffle":
        # Preserve every frame's unordered sets, the current slots, activity summaries and labels.
        # Independently randomize earlier slot correspondence within each side.
        rng = np.random.default_rng(1414)
        shape = (*x.shape[:2], 2, 5)
        # Only current survivors can swap. Leave every absence mask unchanged.
        live = x[:, -1, :, 14].cpu().numpy().reshape(len(x), 1, 2, 5).astype(bool)
        order = np.where(live, rng.random(shape), 2 + np.arange(5)).argsort(axis=-1)
        ranks = np.where(live, np.cumsum(live, axis=-1) - 1, 0)
        order = np.where(live, np.take_along_axis(order, ranks, axis=-1), np.arange(5))
        order[:, -1] = np.arange(5)
        view = x.reshape(*shape, -1)
        index = torch.as_tensor(order, device=x.device)[..., None].expand_as(view)
        return view.gather(3, index).reshape_as(x)
    raise ValueError(mode)


if __name__ == "__main__":
    for mode in ["static", "shuffle", "average"]:

        def build(d, h, r, device, variant=mode):
            c, x, alive = activity_inputs(d, h, r, device)
            return c, transform(x, variant), alive

        print(mode, flush=True)
        recipes = {k: v for k, v in RECIPES.items() if mode != "shuffle" or k != "now"}
        main(recipes, "identity_" + mode, STAGES, build)
