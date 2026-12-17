"""Model the next teammate response conditional on each possible first victim."""

import numpy as np
import torch
from history16 import OUT
from torch import nn
from trades16 import labels


def credited(live):
    who = np.load(OUT / "outcomes-local.npz")["who"][: len(live)]
    slot = np.arange(10)
    valid = live[:, :, None] & live[:, None, :] & (slot[:, None] // 5 != slot // 5)
    assigned = (slot[None, :, None] == who[:, None, :]) & valid
    return np.where(valid & assigned.any(1, keepdims=True), assigned, -1).astype(np.float32)


def targets(truth, live, win, credit=False):
    first = truth[..., 21] > 0
    i, j, _, a = labels(live)
    slot = np.arange(10)
    allowed = (slot[:, None] // 5 == slot // 5) & (slot[:, None] != slot)
    valid = first[:, :, None] & live[:, None, :] & allowed
    assert valid[i, j, a].all()
    response = np.where(valid, 0, -1)
    response[i, j, a] = 1
    answered = response.max(2) == 1
    # Supervise the loss-only and traded win forecasts on disjoint cases.
    truth = truth.copy()
    truth[..., 23][answered] = -1
    result = np.concatenate([truth, response, np.where(answered, win[:, None], -1)[..., None]], -1)
    if credit:
        result = np.concatenate([result, credited(live)], -1)
    return result.astype(np.float32)


class Trade(nn.Module):
    def __init__(self, independent, credit=False):
        super().__init__()
        self.independent = independent
        self.context = nn.Sequential(nn.Linear(70, 24), nn.SiLU(), nn.Linear(24, 1))
        self.bonus = nn.Linear(34, 1)
        for layer in (self.context[-1], self.bonus):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

        self.credit = None
        if credit:
            self.credit = nn.Sequential(nn.Linear(70, 24), nn.SiLU(), nn.Linear(24, 1))
            nn.init.zeros_(self.credit[-1].weight)
            nn.init.zeros_(self.credit[-1].bias)

    def forward(self, aux, severity, state, pairs, alive, changed):
        slot = torch.arange(10, device=state.device)
        side = slot // 5
        enemy = side[:, None] != side
        active = alive[:, :, None] & alive[:, None, :]
        valid = active & ~enemy & (slot[:, None] != slot)
        # m[k,j] approximates the chance that k eliminates j.
        m = (aux[..., 5:].sigmoid() * severity.sigmoid()).detach() * active * enemy
        features = torch.cat(
            [
                state[:, :, None, :32].expand(-1, -1, 10, -1),
                state[:, None, :, :32].expand(-1, 10, -1, -1),
                pairs[..., :6],
            ],
            -1,
        )
        if self.credit is not None:
            # Redistribute existing risk over active opposing players.
            logits = m.clamp_min(1e-9).log() + self.credit(features).squeeze(-1)
            share = logits.masked_fill(~(alive[:, :, None] & enemy), -1e6).softmax(1)
            m = share * m.sum(1, keepdim=True)
        weights = m.sum(2, keepdim=True) * active * enemy if self.independent else m
        attacker = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
        # Each entry [j,a] combines paths from k to j and a to k.
        path = (m @ attacker).transpose(1, 2)
        scores = path.clamp_min(1e-9).log() + self.context(features).squeeze(-1)
        scores = scores.masked_fill(~valid, -torch.inf)
        prob = torch.cat([scores, torch.zeros_like(scores[:, :, :1])], 2).softmax(2)[..., :10]
        win = changed + (1 - 2 * side) * nn.functional.softplus(self.bonus(state).squeeze(-1))
        result = torch.cat([torch.logit(prob, eps=1e-7), win[..., None]], -1)
        if self.credit is not None:
            result = torch.cat([result, torch.logit(share, eps=1e-7)], -1)
        return result
