"""Measure local vertical separation at two horizontal distance scales."""

import torch
from sequence15 import run

MODES = ["zero", "planar", "same", "different", "signed", "all"]


def extra(x, mode):
    pos = x[..., :3] * x.new_tensor([2.0, 2.0, 0.6])
    live = x[..., 14] > 0
    xy = torch.cdist(pos[..., :2], pos[..., :2])
    dz = pos[..., None, :, 2] - pos[..., :, None, 2]
    slot = torch.arange(10, device=x.device)
    side = slot[:, None] // 5 == slot[None, :] // 5
    features = []
    for group in [side & ~torch.eye(10, device=x.device, dtype=torch.bool), ~side]:
        mask = live[..., None, :] & live[..., :, None] & group
        for scale in [0.25, 1.0]:
            w = torch.exp(-xy / scale) * mask
            close = torch.exp(-dz.abs() / 0.10)
            if mode == "planar":
                features.extend([w.sum(-1), w.amax(-1), w.square().sum(-1), w.square().amax(-1)])
            else:
                for name, part in [
                    ("same", close),
                    ("different", 1 - close),
                    ("signed", dz.clamp(0, 1)),
                    ("signed", (-dz).clamp(0, 1)),
                ]:
                    features.append((w * part).sum(-1) if mode in [name, "all"] else torch.zeros_like(w[..., 0]))
    return torch.stack(features, -1)


def transform(inputs, mode):
    c, x, a = inputs
    z = torch.cat([extra(part, mode) for part in x.split(128)])
    assert z.shape == (*x.shape[:-1], 16) and torch.isfinite(z).all()
    return c, torch.cat([x, z], -1), a


def check():
    torch.manual_seed(15)
    x = torch.randn(5, 17, 10, 76)
    x[..., 14] = 1
    x[:, :, 4, 14] = 0
    order = [1, 3, 4, 2, 0, 9, 7, 5, 8, 6]
    z = extra(x, "all")
    assert not z[:, :, 4].any() and not extra(x, "zero").any()
    torch.testing.assert_close(z, extra(x, "same") + extra(x, "different") + extra(x, "signed"))
    torch.testing.assert_close(z[:, :, order], extra(x[:, :, order], "all"))
    x[..., 2] += 3
    torch.testing.assert_close(z, extra(x, "all"))
    print("Height offset, ordering and mask checks passed", flush=True)


if __name__ == "__main__":
    check()
    run(
        [(17, True, 1, m) for m in MODES],
        seeds=(315, 415, 515),
        prefix="vertical",
        table="vertical",
        transform=transform,
    )
