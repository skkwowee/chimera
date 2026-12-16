"""Supervise future movement relative to all other current positions during winner training."""

import sys

import numpy as np
import pandas as pd
import torch
from checksubstitute15 import interval
from pairflow15 import Messages, view
from revision15 import windows
from steady15 import main
from steadyassign15 import FRESH
from swing15 import DEST, load_forecasts, weights
from torch import nn
from torch.nn import functional as F

MODES = ("moving", "scrambled", "plain", "static")


def labels(h, prev):
    n = len(h)
    j = np.flatnonzero(prev >= 0)
    i = prev[j]
    assert len(set(i)) == len(i)
    now = h[i, -1]
    future = h[j, -1]
    anchor = now[:, :, None, :3]
    gap = np.linalg.norm(now[:, None, :, :3] - anchor, axis=-1)
    later = np.linalg.norm(future[:, None, :, :3] - anchor, axis=-1)
    alive = now[:, :, 5] > 0
    valid = alive[:, :, None] & alive[:, None, :] & ~np.eye(10, dtype=bool)
    result = np.full((n, 10, 10), -1, np.int64)
    state = np.select([future[:, None, :, 5] <= 0, gap - later >= 250, later - gap >= 250], [3, 0, 2], default=1)
    result[i] = np.where(valid, state, -1)
    return result


def shuffled(target):
    z = target.reshape(-1, 5)
    valid = z >= 0
    order = np.argsort(~valid, axis=1, kind="stable")
    peer = np.take_along_axis(order, valid.cumsum(1) % valid.sum(1, keepdims=True).clip(min=1), axis=1)
    moved = np.where(valid, np.take_along_axis(z, peer, axis=1), -1)
    np.testing.assert_array_equal(np.sort(moved, axis=1), np.sort(z, axis=1))
    return moved.reshape(target.shape)


class PairPrediction(Messages):
    def __init__(self, mode):
        super().__init__(mode)
        self.left = nn.Linear(64, 24)
        self.right = nn.Linear(64, 24)
        self.edgeout = nn.Linear(16, 24)
        self.future = nn.Sequential(nn.SiLU(), nn.Linear(24, 4))

    def forward(self, c, x, alive):
        self.edge_features = self.edge(x[:, -1, :, 76:].reshape(len(x), 10, 10, 18))
        return super().forward(c, x, alive)

    def readout(self, c, z, valid):
        self.logits = self.future(
            self.left(z)[:, :, None] + self.right(z)[:, None, :] + self.edgeout(self.edge_features)
        )
        return super().readout(c, z, valid)


def run(transfer, test, transform=view, study="pairfuture", factory=PairPrediction):
    from features14 import development

    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    prev, _ = windows(d, h)
    lab = labels(h, prev)
    peer = shuffled(lab)
    if test:
        order = [3, 0, 4, 1, 2, 6, 7, 9, 5, 8]
        np.testing.assert_array_equal(labels(h[:, :, order], prev), lab[:, order][:, :, order])
        assert (lab >= 0).sum() > 0
        assert (lab != peer).any()
        model = factory("moving").eval()
        x = torch.randn(4, 17, 10, 76)
        a = torch.ones(4, 10, dtype=torch.bool)
        c = torch.randn(4, 55)
        y = model(*transform((c, x, a), "moving"))
        logits = model.logits
        torch.testing.assert_close(model(*transform((c, x[:, :, order], a[:, order]), "moving")), y)
        torch.testing.assert_close(model.logits, logits[:, order][:, :, order])
        (y.sum() + logits.sum()).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        print("Checked pair labels, shuffling, permutation and gradients", flush=True)
        device = "cpu"
    else:
        device = "cuda"
    target = torch.tensor(lab, device=device)
    fake = torch.tensor(peer, device=device)

    def objective(model, b, w, mode):
        t = (fake if mode == "scrambled" else target)[b]
        logit = model.logits[: len(b)]
        loss = F.cross_entropy(logit.flatten(0, 2), t.flatten(), ignore_index=-1, reduction="none").view(len(b), -1)
        mean = loss.sum(1) / (t >= 0).sum((1, 2)).clamp_min(1)
        return (0 if mode == "plain" else 0.5) * (mean * w).mean()

    suffix = "maps" if transfer else ""
    out = {}

    @torch.no_grad()
    def save(model, c, x, active, te, j):
        if model.mode == "plain":
            return
        if model.mode not in out:
            out[model.mode] = np.zeros((len(dev), 10, 10, 4), np.float32)
        for b in te.split(512):
            model(c[b], x[b], active[b])
            out[model.mode][b.cpu().numpy()] += model.logits.softmax(-1).cpu().numpy() / len(FRESH)

    main(
        transfer,
        test,
        transform,
        MODES,
        study=study,
        seeds=FRESH,
        after_fit=save,
        factory=factory,
        auxiliary=objective,
    )
    for name, v in out.items():
        np.testing.assert_allclose(v.sum(-1), 1, atol=1e-6)
        np.save(DEST / f"{study}{suffix}-local-{name}.npy", v)


def score(transfer, study="pairfuture"):
    from checksteady15 import main as winner
    from features14 import development

    prefix = study + ("maps" if transfer else "")
    winner(transfer, False, study=(study, MODES))
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    prev, groups = windows(d, h)
    lab = labels(h, prev)[: len(dev)]
    same = np.arange(10)[:, None] // 5 == np.arange(10)[None] // 5
    rows = []
    for key, side in [("team", same), ("opponents", ~same)]:
        valid = (lab >= 0) & side
        scores = {}
        for name in ("moving", "static", "scrambled"):
            pred = np.load(DEST / f"{prefix}-local-{name}.npy")
            loss = ((pred - np.eye(4)[lab.clip(min=0)]) ** 2).sum(-1)
            scores[name] = (loss * valid).sum((1, 2)) / valid.sum((1, 2)).clip(min=1)
        for subset, mask in [("all", valid.any((1, 2))), ("quiet", valid.any((1, 2)) & groups["quiet"][: len(dev)])]:
            frame = dev[mask]
            w = weights(frame)
            for ctrl in ("static", "scrambled"):
                a, b = scores[ctrl][mask], scores["moving"][mask]
                rows.append(
                    dict(
                        side=key,
                        group=subset,
                        control=ctrl,
                        windows=mask.sum(),
                        pairs=valid[mask].sum(),
                        reference=w @ a,
                        brier=w @ b,
                        **interval(frame, w, a - b),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / f"{prefix}_pairs.csv", index=False)


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    if "--score" in sys.argv:
        score(transfer)
    else:
        run(transfer, "--test" in sys.argv)
