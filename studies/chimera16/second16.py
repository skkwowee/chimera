"""Conditional second elimination after each possible first elimination."""

import numpy as np
import torch
from history16 import OUT
from torch import nn


def targets(truth, live, win):
    ticks = np.load(OUT / "outcomes-local.npz")["when"][: len(live)]
    first = truth[..., 21] > 0
    later = (ticks > 0) & ~first
    second = later & (ticks == np.where(later, ticks, 321).min(1, keepdims=True))
    unique = first.sum(1) == 1
    # No arbitrary ordering among simultaneous first eliminations.
    valid = unique[:, None, None] & first[:, :, None] & live[:, None, :] & ~first[:, None, :]
    prob = np.where(valid, second[:, None, :] / second.sum(1)[:, None, None].clip(min=1), -1)
    observed = prob > 0
    truth = truth.copy()
    truth[..., 23][observed.any(2) | ~unique[:, None]] = -1
    assert np.array_equal(observed.any(2).any(1), unique & second.any(1))
    return np.concatenate([truth, prob, np.where(observed, win[:, None, None], -1)], -1).astype(np.float32)


class Second(nn.Module):
    def __init__(self, independent, shared=False):
        super().__init__()
        self.independent = independent
        self.shared = shared
        self.net = nn.Sequential(nn.Linear(73, 32), nn.SiLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

        if shared:
            self.overlap = nn.Linear(3, 2, bias=False)
            nn.init.zeros_(self.overlap.weight)
            with torch.no_grad():
                self.overlap.weight[0, 0] = 1

    def forward(self, state, pairs, alive, changed, risk, aux, severity, rotation):
        slot = torch.arange(10, device=state.device)
        side = slot // 5
        same = side[:, None] == side
        valid = alive[:, :, None] & alive[:, None, :] & (slot[:, None] != slot)
        sender = state[:, :, None, :32].expand(-1, -1, 10, -1)
        receiver = state[:, None, :, :32].expand(-1, 10, -1, -1)
        hits = aux[..., 5:].detach().sigmoid()
        relational = torch.cat([pairs[..., :6], hits[..., None], hits.transpose(1, 2)[..., None]], -1)
        if self.independent and not self.shared:
            relational = torch.zeros_like(relational)
        features = torch.cat([sender, receiver, relational, same[None, :, :, None].expand(len(state), -1, -1, -1)], -1)
        adjust, impact = self.net(features).unbind(-1)
        if self.shared:
            # Approximate each victim's attacker distribution, then compare sources.
            mass = hits * severity.detach().sigmoid() * alive[:, :, None] * alive[:, None, :] * (~same)
            weight = mass / mass.sum(1, keepdim=True).clamp_min(1e-9)
            alternate = weight.gather(1, rotation[:, :, None].expand_as(weight)) if self.independent else weight
            overlap = weight.transpose(1, 2) @ alternate
            concentration = (alternate.square().sum(1)[:, None, :] * weight.square().sum(1)[:, :, None]).sqrt()
            similarity = overlap / concentration.clamp_min(1e-8)
            common = weight.transpose(1, 2) @ (alternate * risk.detach().sigmoid().transpose(1, 2))
            bump, delta = self.overlap(torch.stack([overlap, similarity, common], -1)).unbind(-1)
            adjust = adjust + bump
            impact = impact + delta
        scores = (risk.detach().transpose(1, 2) + adjust).masked_fill(~valid, -torch.inf)
        prob = torch.cat([scores, torch.zeros_like(scores[:, :, :1])], 2).softmax(2)[..., :10]
        win = changed[:, :, None] + (2 * side - 1) * nn.functional.softplus(impact)
        return torch.cat([torch.logit(prob, eps=1e-7), win], -1)
