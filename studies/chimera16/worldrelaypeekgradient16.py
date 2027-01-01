"""Separate winner gradients through directed pair probabilities and their shared encoder."""

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from worldrelaypeekconvert16 import OUT, damage, fit, history, inputs, inventory, models, projections

NAMES = ["direct", "aux", "joint", "stop", "isolated"]


def train(direct, z, side, win, hit, tr, te, *, frozen=None, detached=False):
    torch.manual_seed(160)
    copies = 3
    n = len(NAMES) if frozen is None else 6

    def gpu(v):
        return torch.as_tensor(v, device="cuda", dtype=torch.float32)

    def init(m, k):
        return (torch.randn(copies, m, k, device="cuda") * (0.5 / m**0.5)).repeat(n, 1, 1).requires_grad_()

    def flag(v):
        return gpu(v).repeat_interleave(copies)[:, None].bool()

    if frozen is None:
        aux = flag([0, 1, 1, 1, 1])
        mixture = flag([0, 0, 1, 1, 1])
        stop = flag([0, 0, 0, 1, 1])
        isolate = flag([0, 0, 0, 0, 1])
    else:
        # direct, auxiliary, joint, fixed linear, residual auxiliary, residual joint
        # Replace the two neural-only controls to keep CUDA batch shapes matched.
        aux = flag([0, 1, 1, 0, 1, 1])
        mixture = flag([0, detached, 1, 1, 0, 1])
        stop = flag([0, detached, detached, 1, 0, 0])
        isolate = flag([0, 0, detached, 0, 0, 0])
        fixed = flag([0, 0, 0, 1, 0, 0])[:, :, None]
        skip = flag([0, detached, detached, 1, 1, 1])[:, :, None]
    encoder = init(z.shape[2], 8)
    score = init(8, 1)
    if frozen is not None:
        with torch.no_grad():
            score[(1 if detached else 3) * copies :].zero_()
    head = init(direct.shape[1] + 32, 1)
    shifts = torch.zeros(n * copies, 1, 2, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([encoder, score, head, shifts], lr=0.025)

    def prepare(mask):
        return (
            gpu(direct[mask]),
            gpu(z[mask]).flatten(0, 1),
            gpu(side[mask]),
            None if frozen is None else gpu(np.log(frozen[mask])),
        )

    def forward(x, a, team, offset):
        h = torch.tanh(a @ encoder)
        logits = (h @ score).reshape(n * copies, -1, 41)
        if offset is not None:
            logits = torch.where(skip, offset + torch.where(fixed, 0.0, logits), logits)
        edge = h.reshape(n * copies, -1, 41, 8)[:, :, :40]
        pooled = []
        for group in [team, 1 - team]:
            g = group[None, :, :, None]
            pooled.extend([(edge * g).sum(2) / 20, edge.masked_fill(~g.bool(), -2).amax(2)])
        context = torch.cat(pooled, 2)
        context = torch.where(isolate[:, :, None], context.detach(), context)
        raw = (torch.cat([x.expand(n * copies, -1, -1), context / 4], 2) @ head).squeeze(-1)
        p = logits.softmax(2)
        q = torch.where(stop[:, :, None], p.detach(), p)[:, :, :40]
        mass = torch.stack([(q * team).sum(2), (q * (1 - team)).sum(2)], 2)
        ordinary = raw.sigmoid()
        estimate = ordinary + (mass * ((raw[:, :, None] + shifts).sigmoid() - ordinary[:, :, None])).sum(2)
        return torch.where(mixture, estimate, ordinary), logits

    data = prepare(tr)
    target = gpu(win[tr]).expand(n * copies, -1)
    pairs = gpu(np.eye(41)[hit[tr]])
    for _ in range(40):
        pred, logits = forward(*data)
        loss = F.binary_cross_entropy(pred, target, reduction="none") - 0.05 * aux * (
            pairs * logits.log_softmax(2)
        ).sum(2)
        opt.zero_grad()
        loss.mean(1).sum().backward()
        opt.step()
    with torch.no_grad():
        pred, logits = forward(*prepare(te))
        return pred.reshape(n, copies, -1).mean(1).cpu().numpy(), logits.softmax(2).reshape(n, copies, -1, 41).mean(
            1
        ).cpu().numpy()


def run():
    d, _, s, teams, pair, _, features, i, j, direct = inputs(resources=True)
    win = d.win.to_numpy(copy=True)
    _, bank = models(d, i, j, features["access"])
    _, burst = history(d, i, j, inventory(d, i, j, bank["own"])["full"])
    z = projections(d, i, j, burst["count"])["path"]
    side = i // 5 == d.k.to_numpy()[:, None] // 5
    assert (side.sum(1) == 20).all()
    hit = damage(d, i, j)
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        pred = np.full((len(NAMES), len(d)), np.nan)
        p = np.full((*pred.shape, 41), np.nan)
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
            pred[:, te], p[:, te] = train(direct, z, side, win, hit, tr, te)
        assert np.isfinite(pred).all()
        np.testing.assert_allclose(p.sum(2), 1, atol=1e-6)
        for task, loss in [
            ("winner", (pred - win) ** 2),
            ("damage", ((p - np.eye(41)[hit]) ** 2).sum(2)),
            ("identity_error", p[:, :, :40].argmax(2) != hit),
        ]:
            keep = hit < 40 if task == "identity_error" else np.ones(len(d), bool)
            err = dict(zip(NAMES, loss.astype(float), strict=True))
            comparisons = [("joint", "aux"), ("joint", "stop"), ("stop", "isolated"), ("isolated", "aux")]
            if task == "winner":
                err["ridge"] = (fit(direct, win, None, s, masks=masks) - win) ** 2
                comparisons.extend(
                    [("aux", "direct"), ("joint", "direct"), ("isolated", "direct"), ("isolated", "ridge")]
                )
            for name, ref in comparisons:
                delta = err[name] - err[ref]
                boot = np.bincount(s, weights=delta * keep)[draws].sum(1) / np.bincount(s, weights=keep)[draws].sum(1)
                low, high = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        ref=ref,
                        n=keep.sum(),
                        loss=err[name][keep].mean(),
                        baseline=err[ref][keep].mean(),
                        delta=delta[keep].mean(),
                        low=low,
                        high=high,
                    )
                )
        print(pd.DataFrame(rows).query("split==@split").to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT / "worldrelaypeekgradient16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
