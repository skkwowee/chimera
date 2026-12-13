"""Per-player trailing activity over two time scales, paired with accumulated round context."""

import torch
from history14 import past_inputs
from joint14 import main

STAGES = (2, 3, 5, 8, 12, 16, 20)
RECIPES = {
    "activity": dict(kind="joint", exponent=1.0),
    "activitySwing": dict(kind="joint", exponent=0.5, direction_weight=0.35),
    "activityNow": dict(kind="joint", exponent=1.0, frames=1),
    "activityStrong": dict(kind="joint", exponent=0.5, direction_weight=0.65, aux_weight=0.1),
    "activityWin": dict(kind="joint", exponent=0.5, win_weight=2.0, frames=5),
}


def trailing(x):
    # Positions, head orientation, posture, health, team and opposing route distances.
    pos = x[..., :3] * x.new_tensor([2.0, 2.0, 0.6])
    turn = torch.diff(x[..., 3:5], dim=1, prepend=x[:, :1, :, 3:5]).norm(dim=-1)
    speed = x[..., 18]
    signals = torch.stack([speed, turn, x[..., 10], x[..., 11], x[..., 12], (speed < 0.08).float()], -1)
    cumulative = signals.cumsum(1)
    t = torch.arange(x.shape[1], device=x.device)
    features = []
    for span in [4, 16]:
        start = (t - span).clamp_min(0)
        length = (t - start).clamp_min(1)[None, :, None, None]
        avg = (cumulative - cumulative[:, start]) / length
        displacement = (pos - pos[:, start]).norm(dim=-1, keepdim=True)
        distance = avg[..., 0:1] * length * 0.12
        efficiency = displacement / distance.clamp_min(0.02)
        state = x[..., [6, 31, 33]]
        features.extend([avg, displacement, efficiency.clamp_max(1), state - state[:, start]])
    return torch.cat(features, -1) * x[..., 14:15]


def activity_inputs(d, h, r, device):
    c, x, alive = past_inputs(d, h, r, device)
    f = torch.cat([trailing(part) for part in x.split(256)])
    assert torch.isfinite(f).all()
    return c, torch.cat([x, f], -1), alive


if __name__ == "__main__":
    main(RECIPES, "activity", STAGES, activity_inputs)
