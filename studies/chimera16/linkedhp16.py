"""Update all players' local health summaries after exchanging two health histories."""

import sys

import torch
from bind16 import HP
from trail16 import run

# isort: split
from social14 import interactions

GROUPS = dict(original=HP, linked=HP, neighbors=HP, level=[6], changes=HP[1:])


def update(name, z, v, i, j):
    if name not in ("linked", "neighbors"):
        return
    # The first input step also has a preceding frame. Use its cached health change.
    pos = z[..., :3] * z.new_tensor([2.0, 2.0, 0.6])
    live = z[..., 14]
    prox = torch.exp(-2 * (pos.unsqueeze(-2) - pos.unsqueeze(-3)).norm(dim=-1)) * live.unsqueeze(-2)
    ids = torch.arange(10, device=z.device)
    same = ids[:, None] // 5 == ids[None, :] // 5
    diff = z[:, :, j, [6, 35]] - z[:, :, i, [6, 35]]
    for mask, cols in [(same & (ids[:, None] != ids[None, :]), [38, 41]), (~same, [47, 50])]:
        w = prox * mask
        scale = (w[..., i] - w[..., j]) / w.sum(-1).clamp_min(0.05) * live
        v[..., cols] += scale.unsqueeze(-1) * diff.unsqueeze(-2)
    if name == "neighbors":
        v[..., HP] = z[..., HP]


def check():
    torch.manual_seed(1730)
    raw = torch.randn(6, 6, 10, 35)
    raw[..., 14] = 1
    raw[:, :, 9, 14] = 0
    raw[..., 6] = torch.rand(6, 6, 10)

    def build(x):
        return torch.cat([x, interactions(x), torch.zeros(6, 6, 10, 22)], -1)[:, 1:]

    z = build(raw)
    for i, j in [(0, 3), (5, 7)]:
        altered = raw.clone()
        altered[:, :, [i, j], 6] = raw[:, :, [j, i], 6]
        v = z.clone()
        for col in HP:
            v[:, :, [i, j], col] = z[:, :, [j, i], col]
        update("linked", z, v, i, j)
        torch.testing.assert_close(v, build(altered), atol=1e-6, rtol=0)
    print("Verified linked updates against recomputed neighbor features")


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
    run("--test" in sys.argv, "--maps" in sys.argv, "linkedhp", GROUPS, update)
