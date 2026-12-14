"""Context on every player from recent changes in relative spacing."""

import torch
from sequence15 import run


def summarize(x, span):
    pos = x[..., :3] * x.new_tensor([2.0, 2.0, 0.6])
    live = x[..., 14] > 0
    dist = torch.cdist(pos, pos)
    past = (torch.arange(x.size(1), device=x.device) - span).clamp_min(0)
    prior = dist[:, past]
    valid = live.unsqueeze(-1) & live.unsqueeze(-2)
    valid = valid & valid[:, past]
    slot = torch.arange(10, device=x.device)
    same = slot[:, None] // 5 == slot[None, :] // 5
    closing = (prior - dist).clamp(-2, 2)
    features = []
    for group in [same & ~torch.eye(10, dtype=torch.bool, device=x.device), ~same]:
        mask = valid & group
        near = torch.exp(-dist / 0.5) * mask
        before = torch.exp(-prior / 0.5) * mask
        shift = near - before
        features.append(
            torch.stack(
                [
                    near.sum(-1),
                    near.amax(-1),
                    shift.sum(-1),
                    shift.amax(-1),
                    shift.amin(-1),
                    (near * closing).sum(-1),
                    (near * closing).amax(-1),
                    (near * closing).amin(-1),
                ],
                -1,
            )
        )
    return torch.cat(features, -1)


def transform(inputs, variant):
    c, x, alive = inputs
    group, span = variant.split("_")
    if group == "zero":
        extra = x.new_zeros((*x.shape[:-1], 16))
    else:
        extra = torch.cat([summarize(part, int(span)) for part in x.split(128)])
        if group == "team":
            extra[..., 8:] = 0
        if group == "other":
            extra[..., :8] = 0
        if group == "static":
            extra[..., 2:8] = 0
            extra[..., 10:] = 0
    assert torch.isfinite(extra).all()
    return c, torch.cat([x, extra], -1), alive


if __name__ == "__main__":
    variants = ["zero_1", "static_1", "both_1", "both_4", "both_8", "team_4", "other_4"]
    run([(17, True, 1, v) for v in variants], seeds=(315, 415, 515), prefix="pairs", table="pairs", transform=transform)
