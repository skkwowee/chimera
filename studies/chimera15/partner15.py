"""Predict each active player's nearest teammate and opponent at the next sample."""

import sys

import numpy as np
import torch
from pairflow15 import Messages
from revision15 import windows
from steady15 import main
from steadyassign15 import FRESH
from swing15 import DEST, load_forecasts
from torch import nn
from torch.nn import functional as F

MODES = ("moving", "static", "current", "plain")


def targets(h, prev, gap=None):
    xyz = h[:, -1, :, :3]
    live = h[:, -1, :, 5] > 0
    if gap is None:
        gap = np.linalg.norm(xyz[:, :, None] - xyz[:, None], axis=-1)
    assert gap.shape == (len(h), 10, 10) and np.isfinite(gap).all()
    side = np.arange(10) // 5
    same = side[:, None] == side[None]
    links = np.stack([same & ~np.eye(10, dtype=bool), ~same])
    eligible = links[None] & live[:, None, :, None] & live[:, None, None, :]
    dist = np.where(eligible, gap[:, None], np.inf)
    current = dist.argmin(-1)
    later = np.full_like(current, -1)
    j = np.flatnonzero(prev >= 0)
    i = prev[j]
    assert len(np.unique(i)) == len(i)
    future = np.where(eligible[i], dist[j], np.inf)
    valid = (
        (eligible[i].sum(-1) >= 2)
        & np.isfinite(future.min(-1))
        & ((future == future.min(-1, keepdims=True)).sum(-1) == 1)
    )
    later[i] = np.where(valid, future.argmin(-1), -1)
    return eligible, np.where(later >= 0, current, -1), later


def edges(x):
    p = x[..., :3] * x.new_tensor([2.0, 2.0, 0.6])
    now = p[:, -1]
    delta = now[:, None] - now[:, :, None]
    gap = delta.norm(dim=-1)
    cols = [gap, delta[..., 2].abs(), torch.exp(-gap)]
    for s in (1, 2, 4):
        v = (now - p[:, -1 - 2 * s]) / s
        dv = v[:, None] - v[:, :, None]
        cols.extend(
            [
                (delta + 5 * dv).norm(dim=-1) - gap,
                (delta - s * dv).norm(dim=-1) - gap,
                dv.norm(dim=-1) * 5,
                (v[:, None] * delta).sum(-1) * 5 / gap.clamp_min(0.01),
                (v[:, :, None] * delta).sum(-1) * 5 / gap.clamp_min(0.01),
            ]
        )
    return torch.stack(cols, -1).clamp(-5, 5)


def transform(original, mode):
    c, x, a = original
    e = torch.cat([edges(v) for v in x.split(512)])
    if mode == "static":
        e[..., 3:] = 0
    return c, torch.cat([x[:, -1:], e.reshape(len(x), 1, 10, -1)], -1), a


class Partners(Messages):
    def __init__(self, mode):
        super().__init__(mode)
        self.pair = nn.Sequential(nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, 2))
        self.idkey = nn.Linear(64, 2)

    def forward(self, c, x, alive):
        e = x[:, -1, :, 76:].reshape(len(x), 10, 10, 18)
        self.raw = self.pair(self.edge(e)) - 2 * e[..., 0:1]
        return super().forward(c, x, alive)

    def readout(self, c, z, valid):
        mask = self.links[None] & valid[:, None, None, :] & valid[:, None, :, None]
        self.logits = (self.raw + self.idkey(z)[:, None]).permute(0, 3, 1, 2).masked_fill(~mask, -1e5)
        return super().readout(c, z, valid)


def run(transfer, test, steps=1, view=transform, modes=MODES, study="partner", seeds=FRESH, gap=None):
    from features14 import development

    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    prev, _ = windows(d, h)
    first = prev
    for _ in range(steps - 1):
        prev = np.where(prev >= 0, first[prev], -1)
    linked = np.flatnonzero(prev >= 0)
    seconds = d.seconds.to_numpy()
    assert (seconds[linked] - seconds[prev[linked]] == 5 * steps).all()
    eligible, now, later = targets(h, prev, gap)
    if test:
        ix = np.nonzero(later >= 0)
        assert eligible[(*ix, later[ix])].all()
        order = [3, 0, 4, 1, 2, 6, 7, 9, 5, 8]
        _, _, new = targets(h[:, :, order], prev, None if gap is None else gap[:, order][:, :, order])
        np.testing.assert_array_equal(np.array(order + [-1])[new], later[:, :, order])
        c = torch.randn(4, 55)
        x = torch.randn(4, 17, 10, 76)
        a = torch.ones(4, 10, dtype=torch.bool)
        net = Partners("moving").eval()
        y = net(*view((c, x, a), "moving"))
        logit = net.logits
        torch.testing.assert_close(net(*view((c, x[:, :, order], a), "moving")), y)
        torch.testing.assert_close(net.logits, logit[:, :, order][:, :, :, order])
        (y.sum() + logit.softmax(-1).square().sum()).backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters())
        print("Checked eligible targets, permutation and gradients", len(ix[0]))
    device = "cpu" if test else "cuda"
    current = torch.tensor(now, device=device)
    future = torch.tensor(later, device=device)

    def objective(model, b, w, mode):
        t = (current if mode == "current" else future)[b]
        scores = model.logits[: len(b)]
        loss = F.cross_entropy(scores.reshape(-1, 10), t.flatten(), ignore_index=-1, reduction="none").view(len(b), -1)
        return (0 if mode == "plain" else 0.25) * (w * loss.sum(1) / (t >= 0).sum((1, 2)).clamp_min(1)).mean()

    out = {}

    @torch.no_grad()
    def save(model, c, x, alive, te, j):
        if model.mode == "plain":
            return
        if model.mode not in out:
            out[model.mode] = np.zeros((len(dev), 2, 10, 10), np.float32)
        for b in te.split(512):
            model(c[b], x[b], alive[b])
            out[model.mode][b.cpu().numpy()] += model.logits.softmax(-1).cpu().numpy() / len(seeds)

    main(
        transfer,
        test,
        view,
        modes,
        study=study,
        seeds=seeds,
        after_fit=save,
        factory=Partners,
        auxiliary=objective,
    )
    prefix = study + ("maps" if transfer else "")
    for name, p in out.items():
        np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
        np.save(DEST / f"{prefix}-local-{name}.npy", p)


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    if "--score" in sys.argv:
        from checksteady15 import main as score

        score(transfer, False, study=("partner", MODES))
    else:
        run(transfer, "--test" in sys.argv)
