"""Directed first-hit distribution with conditional cover, kill and return-kill probabilities."""

import numpy as np
import torch
from torch.nn import functional as F
from worldnet16 import World, gpu, rotate


def shuffle(labels, live):
    idx = rotate(live)
    a = np.arange(50) // 5
    b = (1 - a // 5) * 5 + np.arange(50) % 5
    out = labels.copy()
    out[:, :50] = labels[np.arange(len(idx))[:, None], 5 * idx[:, a] + idx[:, b] % 5]
    np.testing.assert_allclose(out[:, :, 0].sum(1), 1)
    return out


class Directed(World):
    def __init__(self, k, dims, mode):
        super().__init__(k, dims)
        self.mode = mode
        a = torch.arange(50, device="cuda") // 5
        b = (1 - a // 5) * 5 + torch.arange(50, device="cuda") % 5
        self.a, self.b = a, b
        for key, n, m in [("pair", 48 + dims[2], 16), ("event", 16, 4), ("impact", 8, 1)]:
            self.w[key] = torch.nn.Parameter(torch.randn(k, n, m, device="cuda") / np.sqrt(n))
            self.w[key + "_b"] = torch.nn.Parameter(torch.zeros(k, 1, m, device="cuda"))
        with torch.no_grad():
            self.w["event_b"].copy_(gpu([-4, -2, 0.5, -3]))
            self.w["impact"].zero_()

    def directed(self, z, e, m, win):
        a, b = self.a, self.b
        pair = torch.cat([z[:, :, a], z[:, :, b], e[:, :, a, b]], -1)
        logits = self.linear("event", F.silu(self.linear("pair", pair)))
        live = (m[:, :, a] * m[:, :, b]).bool()
        first = logits[..., 0].masked_fill(~live, -1e4)
        prob = torch.cat([first, torch.zeros_like(first[:, :, :1])], -1).softmax(-1)
        help_ok = (m.reshape(*m.shape[:2], 2, 5).sum(-1)[:, :, b // 5] > 1).float()
        support, kill, ret = logits[..., 1:].sigmoid().unbind(-1)
        outcomes = torch.stack([support * help_ok, kill, kill * ret * help_ok], -1)
        seq = torch.cat([prob[:, :, :50, None], outcomes], -1)
        mass = torch.cat([prob[:, :, :50, None], prob[:, :, :50, None] * outcomes], -1)
        agg = mass.reshape(*m.shape[:2], 2, 25, 4).sum(3).flatten(2)
        if self.mode != "disconnected":
            win = win + self.linear("impact", agg).squeeze(-1)
        return win, torch.cat([seq, torch.stack([prob[:, :, 50], *([torch.zeros_like(win)] * 3)], -1).unsqueeze(2)], 2)


def cost(pred, truth):
    mass = truth[..., 0]
    race = -(mass * pred[..., 0].clamp_min(1e-8).log()).sum(2)
    follow = ((pred[..., 1:] - truth[..., 1:]).square().sum(3) * mass).sum(2)
    return (0.25 * race + follow).mean(1)
