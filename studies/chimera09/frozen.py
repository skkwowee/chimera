"""Frozen inference architecture from the full motion run."""

import copy

import numpy as np
import torch
from temporal import transform
from torch import nn

maps = ["de_mirage", "de_dust2", "de_inferno", "de_ancient"]


def features(history, meta):
    # Inputs cover t-4 through t at half-second intervals.
    edge, valid, context = transform(history, meta)
    a, b = np.triu_indices(5, 1)
    xy = history[..., :2]
    active = history[:, -1, :, 2] > 0
    pair = active[:, a] & active[:, b]
    r = xy[:, :, a] - xy[:, :, b]
    dist = np.linalg.norm(r, axis=-1).transpose(0, 2, 1) * pair[..., None]
    order = np.lexsort(dist.transpose(2, 0, 1), axis=1)
    np.testing.assert_allclose(np.take_along_axis(dist, order[..., None], axis=1), edge[:, :, :9])
    velocity = np.diff(xy, axis=1) * 10
    va, vb = velocity[:, :, a], velocity[:, :, b]

    def norm(q):
        return np.linalg.norm(q, axis=-1)

    # Pair-invariant speeds and alignment. No absolute coordinates or headings.
    stats = [(norm(va) + norm(vb)) / 2, abs(norm(va) - norm(vb)), norm(va - vb), norm((va + vb) / 2)]
    extra = np.concatenate([q.transpose(0, 2, 1) for q in stats], axis=2)
    extra = np.take_along_axis(extra, order[..., None], axis=1)
    extra = np.clip(extra, 0, 3) * valid.numpy()[..., None]
    return torch.cat([edge, torch.from_numpy(extra)], 2), valid, context


class Forecaster(nn.Module):
    def __init__(self, width=49):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(67, 32), nn.SiLU(), nn.Linear(32, 1))
        self.local = nn.ModuleList([copy.deepcopy(self.head) for _ in maps])

    def forward(self, e, mask, ctx, idx):
        z = self.encoder(e)
        avg = (z * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        mx = z.masked_fill(~mask.bool()[:, :, None], -torch.inf).amax(1)
        f = torch.cat([avg, mx, ctx], 1)
        base = self.head(f)
        local = torch.cat([layer(f) for layer in self.local] + [base], 1)
        return torch.cat([base, local.gather(1, idx[:, None])], 1)
