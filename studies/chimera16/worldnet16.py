"""Batched fold-local ten-slot latent transition model. No access to future labels in forward."""

import numpy as np
import torch
from torch.nn import functional as F


def gpu(a):
    return torch.as_tensor(a, device="cuda", dtype=torch.float32)


def rotate(live):
    idx = np.tile(np.arange(10), (len(live), 1))
    for offset in (0, 5):
        for i, row in enumerate(live[:, offset : offset + 5]):
            ids = np.flatnonzero(row) + offset
            idx[i, ids] = np.roll(ids, 1)
    return idx


class World(torch.nn.Module):
    def __init__(self, k, dims, width=24):
        super().__init__()
        self.w = torch.nn.ParameterDict()

        def add(key, a, b):
            self.w[key] = torch.nn.Parameter(torch.randn(k, a, b, device="cuda") / np.sqrt(a))
            self.w[key + "_b"] = torch.nn.Parameter(torch.zeros(k, 1, b, device="cuda"))

        node, hist, edge, context = dims
        add("node", node + hist + context, width)
        add("edge", edge, 2)
        add("query", width, 8)
        add("key", width, 8)
        add("step", width * 3 + 6, width)
        add("out", width, 6)
        add("value", context + 2 * width + 24, 24)
        add("win", 24, 1)
        add("skip", context, 1)
        with torch.no_grad():
            self.w["out_b"].copy_(gpu([-2, -1, -3, -4, -2, -1]))
            self.w["skip"].zero_()

    def linear(self, key, x):
        y = torch.baddbmm(self.w[key + "_b"], x.flatten(1, -2), self.w[key])
        return y.reshape(*x.shape[:-1], -1)

    def forward(self, x, h, e, m, c, roll):
        live = m.unsqueeze(-1)
        z = F.silu(self.linear("node", torch.cat([x, h, c.unsqueeze(2).expand(-1, -1, 10, -1)], -1))) * live

        def pool(a):
            return a.reshape(*m.shape[:2], 2, 5, -1).sum(3).flatten(2) / 3

        initial = pool(z)
        bias = self.linear("edge", e).movedim(-1, 2)
        bias = bias.masked_fill(~m.bool()[:, :, None, None, :], -1e4)
        p = torch.zeros_like(x[..., :6])
        steps = []
        for _ in range(2):
            q = self.linear("query", z)
            k = self.linear("key", z)
            logits = (q @ k.transpose(-1, -2)) / np.sqrt(8)
            weights = (bias + logits.unsqueeze(2)).softmax(-1)
            msg = (weights @ z.unsqueeze(2)).transpose(2, 3).flatten(3)
            z = (0.5 * z + F.silu(self.linear("step", torch.cat([z, msg, p], -1)))) * live
            p = self.linear("out", z).sigmoid() * live
            steps.append(p)
        future = torch.stack(steps, 2)
        path = torch.cat([pool(t) for t in steps], -1)
        if not roll:
            path = path * 0
        value = F.silu(self.linear("value", torch.cat([c, initial, path], -1)))
        win = (self.linear("win", value) + self.linear("skip", c)).squeeze(-1)
        if hasattr(self, "directed"):
            win, pair = self.directed(z, e, m, win)
            return win, future, pair
        return win, future


def fit(arrays, r, folds, mode, seed, steps=220, batch=48, pairs=None):
    tr, te = folds
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    static, hist, edge, live, global_state, y, mask, win = arrays
    if mode == "swap":
        hist = hist[np.arange(len(r))[:, None], rotate(live)]
    if mode == "silent":
        hist = hist.copy()
        hist[:, :, [6, 7, 14, 15]] = 0
        global_state = global_state.copy()
        global_state[:, -6:] = 0
    x, h, e, m, c, target, valid, label = map(gpu, (static, hist, edge, live, global_state, y, mask, win))
    dims = [a.shape[-1] for a in (x, h, e, c)]
    if pairs is not None:
        from worlddirected16 import Directed, cost, shuffle

        pair_targets = gpu(shuffle(pairs, live) if mode == "wrong" else pairs)
    out = np.full((len(r), 121 if pairs is None else 205), np.nan, "f")
    count = np.bincount(r)[r]
    roll = pairs is not None or mode in ("world", "swap", "silent", "latent")
    for lo in range(0, len(tr), 16):
        train = tr[lo : lo + 16]
        net = World(len(train), dims) if pairs is None else Directed(len(train), dims, mode)
        opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.08, fused=True)
        prob = train / count
        draws = np.stack([rng.choice(len(r), (steps, batch), p=w / w.sum()) for w in prob])
        draws = torch.as_tensor(draws, device="cuda")
        w = gpu(train.astype("f"))
        mean = w @ c / w.sum(1, keepdim=True)
        std = (w @ c.square() / w.sum(1, keepdim=True) - mean.square()).clamp_min(0.04).sqrt()

        def predict(i, net=net, mean=mean, std=std):
            features = ((c[i] - mean[:, None]) / std[:, None]).clamp(-4, 4)
            return net(x[i], h[i], e[i], m[i], features, roll)

        for step in range(steps):
            ids = draws[:, step]
            opt.zero_grad(set_to_none=True)
            value, forecast, *directed = predict(ids)
            loss = F.binary_cross_entropy_with_logits(value, label[ids], reduction="none").mean(1)
            if mode not in ("direct", "latent"):
                err = (forecast - target[ids]).square() * valid[ids]
                loss = loss + 8 * err.sum((1, 2, 3, 4)) / valid[ids].sum((1, 2, 3, 4)).clamp_min(1)
            if pairs is not None:
                loss = loss + cost(directed[0], pair_targets[ids])
            loss.sum().backward()
            opt.step()
        with torch.no_grad():
            groups = [np.flatnonzero(te == j) for j in range(lo, lo + len(train))]
            for start in range(0, max(map(len, groups)), 256):
                subset = [ids[start : start + 256] for ids in groups]
                size = max(map(len, subset))
                ii = np.stack([np.pad(ids, (0, size - len(ids))) for ids in subset])
                pred, states, *directed = predict(torch.as_tensor(ii, device="cuda"))
                if directed:
                    states = directed[0]
                block = torch.cat([pred.sigmoid().unsqueeze(-1), states.flatten(2)], 2).cpu().numpy()
                for j, ids in enumerate(subset):
                    out[ids] = block[j, : len(ids)]
    assert np.isfinite(out).all()
    return out
