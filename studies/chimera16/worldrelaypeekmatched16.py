"""Compare direct, auxiliary and marginalized winner heads on identical pooled pair inputs."""

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from worldrelaypeekconvert16 import OUT, damage, fit, history, inputs, inventory, labels, models, projections


def pooled(z, i, k):
    ally = i // 5 == k[:, None] // 5
    parts = []
    for mask in (ally, ~ally):
        a = z[:, :40][mask].reshape(len(z), 20, -1)
        parts.extend([a.mean(1), a.max(1)])
    return np.column_stack(parts)


NAMES = ["direct", "aux", "mix", "shuffle_aux", "shuffle_mix", "light_aux", "light_mix", "compact"]


def train(direct, rich, win, state, tr, te):
    torch.manual_seed(160)
    copies = 4
    count = len(NAMES)

    def gpu(v):
        return torch.as_tensor(v, device="cuda", dtype=torch.float32)

    def init(m, n):
        return (torch.randn(copies, m, n, device="cuda") * (0.5 / m**0.5)).repeat(count, 1, 1).requires_grad_()

    # Scale each group by its width, keeping pooled features small relative to resources.
    x = np.c_[direct, (rich - rich[tr].mean(0)) / np.sqrt(rich.shape[1])]
    data = gpu(x).expand(count, -1, -1).clone()
    data[-1, :, direct.shape[1] :] = 0
    data = data.repeat_interleave(copies, 0)
    observed = np.tile(state[tr], (count, 1))
    observed[3:5] = np.random.default_rng(16).permutation(state[tr])
    hot = gpu(np.eye(5)[observed]).repeat_interleave(copies, 0)
    mix = gpu([0, 0, 1, 0, 1, 0, 1, 0]).repeat_interleave(copies)[:, None]
    aux = gpu([0, 1, 1, 1, 1, 0.1, 0.1, 0]).repeat_interleave(copies)[:, None]
    hidden = init(x.shape[1], 16)
    head = init(17, 6)
    shift = torch.zeros(count * copies, 1, 4, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([hidden, head, shift], lr=0.015)

    def forward(a):
        h = torch.tanh(a @ hidden)
        out = F.pad(h, (0, 1), value=1) @ head
        return out[:, :, 0], out[:, :, 1:]

    target = gpu(win[tr]).expand(count * copies, -1)
    a = data[:, tr]
    for _ in range(32):
        logit, scores = forward(a)
        conditional = logit + mix * (hot[:, :, 1:] * shift).sum(2)
        loss = F.binary_cross_entropy_with_logits(conditional, target, reduction="none") - 0.5 * aux * (
            hot * scores.log_softmax(2)
        ).sum(2)
        opt.zero_grad()
        loss.mean(1).sum().backward()
        opt.step()
    with torch.no_grad():
        logit, scores = forward(data[:, te])
        states = (logit[:, :, None] + F.pad(shift, (1, 0))).sigmoid()
        pred = torch.where(mix.bool(), (states * scores.softmax(2)).sum(2), logit.sigmoid())
        return pred.reshape(count, copies, -1).mean(1).cpu().numpy()


def run():
    d, _, s, teams, pair, _, features, i, j, direct = inputs(resources=True)
    win = d.win.to_numpy(copy=True)
    _, bank = models(d, i, j, features["access"])
    _, burst = history(d, i, j, inventory(d, i, j, bank["own"])["full"])
    z = projections(d, i, j, burst["count"])["path"]
    rich = pooled(z, i, d.k.to_numpy())
    hit, lead, _ = damage(d, i, j, timing=True, horizon=32)
    converted = labels(d, i, j, hit, lead)[1]
    same = i[np.arange(len(d)), hit.clip(max=39)] // 5 == d.k.to_numpy() // 5
    state = np.where(hit == 40, 0, np.where(same, 1, 2) + 2 * converted)
    print("state", np.bincount(state), "features", direct.shape, rich.shape)
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    denom = np.bincount(s)[draws].sum(1)
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        pred = np.full((len(NAMES), len(d)), np.nan)
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
            pred[:, te] = train(direct, rich, win, state, tr, te)
        assert np.isfinite(pred).all()
        losses = dict(zip(NAMES, (pred - win) ** 2, strict=True))
        losses["ridge"] = (fit(direct, win, None, s, masks=masks) - win) ** 2
        for name, ref in [
            ("direct", "compact"),
            ("direct", "ridge"),
            ("aux", "direct"),
            ("aux", "shuffle_aux"),
            ("mix", "direct"),
            ("mix", "aux"),
            ("mix", "shuffle_mix"),
            ("light_aux", "direct"),
            ("light_mix", "direct"),
            ("light_mix", "light_aux"),
            ("light_mix", "mix"),
            ("mix", "ridge"),
        ]:
            delta = losses[name] - losses[ref]
            boot = np.bincount(s, weights=delta)[draws].sum(1) / denom
            low, high = np.quantile(boot, [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=name,
                    ref=ref,
                    n=len(d),
                    brier=losses[name].mean(),
                    baseline=losses[ref].mean(),
                    delta=delta.mean(),
                    low=low,
                    high=high,
                )
            )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "worldrelaypeekmatched16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
