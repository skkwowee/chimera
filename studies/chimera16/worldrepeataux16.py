"""Matched joint training controls. Only current state and forecasts at inference."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Network(nn.Module):
    def __init__(self, width, context):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, 16), nn.SiLU())
        self.transition = nn.Linear(16, 2)
        self.winner = nn.Linear(context + 16, 1)
        self.shift = nn.Parameter(torch.zeros(2))

    def forward(self, x, state, g, a, count, mode):
        h = self.encoder(x)
        n = len(state)
        score = x.new_full((n, 21), -torch.inf)
        score[:, 20] = 0
        logits = self.transition(h)
        score[g, a] = logits[:, 0]
        score[g, a + 10] = logits[:, 1]
        pooled = h.new_zeros(n, 16).index_add(0, g, h) / count
        raw = self.winner(torch.cat([state, pooled], 1)).flatten()
        if mode == "mix":
            mass = score.softmax(1).detach()
            prob = torch.stack([mass[:, :10].sum(1), mass[:, 10:20].sum(1), mass[:, 20]], 1)
            branch = raw[:, None] + F.pad(self.shift, (0, 1))
            return (prob * branch.sigmoid()).sum(1), score
        return raw.sigmoid(), score


def controls(z, state, g, a, target, win, series, fold):
    def tensor(x, dtype=torch.float32):
        return torch.as_tensor(x, device="cuda", dtype=dtype)

    x = tensor(z[:, 1:])
    context = tensor(state[:, 1:])
    row = tensor(g, torch.long)
    slot = tensor(a, torch.long)
    count = tensor(np.bincount(g))[:, None]
    y = tensor(win)
    label = tensor(target, torch.long)
    results = {}
    for mode in ("direct", "aux", "mix"):
        forecasts = []
        for seed in (16, 17, 18):
            pred = np.full(len(state), np.nan)
            for f in np.unique(fold):
                test = fold == f
                train = tensor(~np.isin(series, series[test]), torch.bool)
                torch.manual_seed(seed)
                model = Network(x.shape[1], context.shape[1]).cuda()
                opt = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.02)
                for _ in range(120):
                    opt.zero_grad()
                    p, score = model(x, context, row, slot, count, mode)
                    loss = F.binary_cross_entropy(p[train], y[train])
                    if mode != "direct":
                        loss = loss + 0.5 * F.cross_entropy(score[train], label[train])
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    p, _ = model(x, context, row, slot, count, mode)
                    pred[test] = p[test].cpu().numpy()
            assert np.isfinite(pred).all()
            forecasts.append(pred)
        results["net_" + mode] = np.mean(forecasts, axis=0)
        print(mode, np.mean((results["net_" + mode] - win) ** 2), flush=True)
    return results
