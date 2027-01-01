"""Marginalize a shared damage forecast to isolate timing and direction supervision."""

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from worldrelaycontest16 import contest
from worldrelayinstant16 import OUT, readout
from worldrelayprior16 import gpu

NAMES = ["direct", "any", "timing", "direction", "joint", "dual", "compact"]
SEEDS = 32


def fit(x, y, label, tr, te):
    torch.manual_seed(160)
    n = len(NAMES)

    def init(m, k):
        return (torch.randn(SEEDS, m, k, device="cuda") * (0.5 / m**0.5)).repeat(n, 1, 1).requires_grad_()

    hidden = init(x.shape[1], 16)
    head = init(17, 18)
    opt = torch.optim.Adam([hidden, head], lr=0.025)

    def forward(a):
        v = torch.tanh(a @ hidden)
        return torch.cat([v, torch.ones_like(v[:, :, :1])], 2) @ head

    # Each row partitions the same 17 possible outcomes.
    j = np.arange(17)
    groups = np.stack([j * 0, j > 0, (j + 3) // 4, np.where(j == 0, 0, 1 + (j - 1) % 4), j])
    groups = np.vstack([groups, groups[2], groups[3]])
    compact = gpu(np.eye(4)[groups[3, label[tr]].clip(max=3)])
    matches = groups[:, label[tr], None] == groups[:, None, :]
    assert matches.any(2).all()
    masks = gpu(matches).bool().repeat_interleave(SEEDS, 0)
    a = gpu(x[tr])
    b = gpu(y[tr]).expand(n * SEEDS, -1)
    active = gpu(np.arange(n) > 0).repeat_interleave(SEEDS)[:, None]
    for _ in range(45):
        q = forward(a)
        main = F.binary_cross_entropy_with_logits(q[:, :, 0], b, reduction="none")
        logp = q[:, :, 1:].log_softmax(2)
        aux = -logp.masked_fill(~masks, -torch.inf).logsumexp(2)
        marginal = -logp[5 * SEEDS : 6 * SEEDS].masked_fill(~masks[3 * SEEDS : 4 * SEEDS], -torch.inf).logsumexp(2)
        dual = 0.5 * (aux[5 * SEEDS : 6 * SEEDS] + marginal)
        small = -(q[6 * SEEDS :, :, 1:5].log_softmax(2) * compact).sum(2)
        loss = main + 0.5 * torch.cat([aux[: 5 * SEEDS], dual, small]) * active
        opt.zero_grad()
        loss.mean(1).sum().backward()
        opt.step()
    with torch.no_grad():
        q = forward(gpu(x[te]))
        pred = q[:, :, 0].sigmoid().reshape(n, SEEDS, -1)
        branch = q[4 * SEEDS : 5 * SEEDS, :, 1:].softmax(2).mean(0)
    return pred.cpu().numpy(), branch.cpu().numpy()


def run():
    d, k, _, _, (x, out), _ = readout(contest)
    y = d.win.to_numpy() == (k < 5)
    code, delay, tie = out[:, 0].T
    direction = np.where(tie, 4, code)
    label = np.where(code == 0, 0, 4 * np.searchsorted([8, 16, 32, 64], delay) + direction)
    print(np.bincount(label, minlength=17))
    assert (label == 0).sum() == 105 and (direction == 4).sum() == 6
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    denom = boot(np.ones(len(y)))
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        pred = np.full((len(NAMES), SEEDS, len(y)), np.nan)
        probs = np.full((len(y), 17), np.nan)
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert tr.any() and not (tr & te).any()
            pred[:, :, te], probs[te] = fit(x, y, label, tr, te)
        assert np.isfinite(pred).all()
        np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
        loss = (pred.mean(1) - y) ** 2
        blocks = ((pred.reshape(len(NAMES), 4, 8, -1).mean(2) - y) ** 2).mean(2)
        for m, r in [(1, 0), (2, 0), (3, 0), (4, 0), (2, 1), (3, 1), (4, 2), (4, 3), (5, 0), (4, 5), (6, 0)]:
            diff = loss[m] - loss[r]
            low, high = np.quantile(boot(diff) / denom, [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=NAMES[m],
                    ref=NAMES[r],
                    brier=loss[m].mean(),
                    baseline=loss[r].mean(),
                    delta=diff.mean(),
                    low=low,
                    high=high,
                    better_blocks=(blocks[m] < blocks[r]).sum(),
                )
            )
        responder = probs[:, 1::4].sum(1)
        call = responder >= 0.5
        hit = call & (code == 1)
        print(split, call.sum(), hit.sum(), responder[call].sum(), sum(hit & (delay >= 16)), np.median(delay[hit]))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "worldrelayfactor16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
