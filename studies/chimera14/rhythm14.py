"""Track duration and transitions of observed player activity in half-second samples."""

import torch
from activity14 import activity_inputs
from joint14 import main

STAGES = (2, 3, 5, 8, 12, 16)
RECIPES = {
    "rhythmNow": dict(kind="joint", exponent=1.0, frames=1),
    "rhythmPool": dict(kind="pool", exponent=1.0, frames=5, rank_weight=0.2),
    "rhythmStrong": dict(kind="joint", exponent=0.5, direction_weight=0.65, aux_weight=0.1),
    "rhythmFull": dict(kind="pool", exponent=1.0),
}


def changes(x):
    live = x[..., 14:15] > 0
    speed = x[..., 18]
    turn = torch.diff(x[..., 3:5], dim=1, prepend=x[:, :1, :, 3:5]).norm(dim=-1)
    flags = torch.stack([speed > 0.08, turn > 0.15, x[..., 10] > 0.5, x[..., 11] > 0.5, x[..., 12] > 0.5], -1)
    steps = torch.arange(x.shape[1], device=x.device).view(1, -1, 1, 1)
    # No movement interval precedes the first frame.
    start = torch.cat([flags[:, :1], flags[:, :-1]], 1)
    flips = (flags != start) & (steps > 1) & live
    age = steps - torch.where(flips, steps - 1, 0).cummax(1).values
    duration = (flags.float() * 2 - 1) * age / 16
    rate = flips.float().cumsum(1) / (steps - 1).clamp_min(1)
    # Variability in orientation and movement since the input window began.
    heading = x[..., 3:5].cumsum(1) / (steps + 1)
    spread = (1 - heading.norm(dim=-1, keepdim=True)).clamp_min(0)
    delta = torch.diff(speed, dim=1, prepend=speed[:, :1]).abs().unsqueeze(-1)
    variation = (delta * (steps > 1)).cumsum(1) / (steps - 1).clamp_min(1)
    v = torch.cat([duration, rate, spread, variation], -1) * live
    grouped = v.reshape(*x.shape[:2], 2, 5, -1)
    mean = grouped.sum(3, keepdim=True) / live.reshape(*x.shape[:2], 2, 5, 1).sum(3, keepdim=True).clamp_min(1)
    return torch.cat([v, (grouped - mean).reshape_as(v) * live], -1)


def rhythm_inputs(d, h, r, device):
    c, x, alive = activity_inputs(d, h, r, device)
    v = torch.cat([changes(chunk) for chunk in x.split(256)])
    assert torch.isfinite(v).all()
    return c, torch.cat([x, v], -1), alive


if __name__ == "__main__":
    main(RECIPES, "rhythm", STAGES, rhythm_inputs)
