"""Per-frame group movement and activity summaries for all ten replay players."""

import torch
from joint14 import inputs, main

STAGES = (2, 3, 5, 8, 12, 16, 20)
RECIPES = {
    "group": dict(kind="joint", exponent=1.0),
    "groupSwing": dict(kind="joint", exponent=0.5, direction_weight=0.35),
    "groupShort": dict(kind="joint", exponent=1.0, frames=5),
    "groupNow": dict(kind="joint", exponent=0.5, frames=1),
    "groupSolo": dict(kind="joint", exponent=1.0, aux_weight=0.0),
}


def interactions(x):
    # Pairwise contributions decrease smoothly with 3D separation.
    pos = x[..., :3] * x.new_tensor([2.0, 2.0, 0.6])
    vel = x[..., 15:18]
    live = x[..., 14].bool()
    side = torch.arange(10, device=x.device) // 5
    same = side[:, None] == side[None, :]
    delta = pos.unsqueeze(-2) - pos.unsqueeze(-3)
    distance = delta.norm(dim=-1)
    proximity = torch.exp(-distance * 2)
    relative = vel.unsqueeze(-2) - vel.unsqueeze(-3)
    separation = (relative * delta).sum(-1) / distance.clamp_min(0.01)
    agreement = vel @ vel.transpose(-1, -2)
    orientation = x[..., 3:5] @ x[..., 3:5].transpose(-1, -2)
    change = torch.diff(x[..., 6], dim=1, prepend=x[:, :1, :, 6])
    speed = x[..., 18]
    activity = torch.stack([speed, x[..., 6], x[..., 10], x[..., 11], change], -1)
    result = [change[..., None]]
    for group in [same & ~torch.eye(10, device=x.device, dtype=torch.bool), ~same]:
        mask = group & live.unsqueeze(-2)
        w = mask * proximity
        mass = w.sum(-1, keepdim=True)
        norm = w / mass.clamp_min(0.05)
        result.extend([mass, norm @ activity])
        for value in [separation, agreement, orientation]:
            result.append((norm * value).sum(-1, keepdim=True))
    return torch.cat(result, -1) * live[..., None]


def social_inputs(d, h, r, device):
    c, x, alive = inputs(d, h, r, device)
    g = torch.cat([interactions(part) for part in x.split(256)])
    assert torch.isfinite(g).all()
    return c, torch.cat([x, g], -1), alive


if __name__ == "__main__":
    main(RECIPES, "social", STAGES, social_inputs)
