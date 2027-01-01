"""Does anticipating an extra frag before the trade improve round value?"""

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from worldrelayinstant16 import OUT, readout


def targets(base, second, ready, best, rivals, dist, clear, angle, killer, log, keys, clock, actor):
    rows = []
    for key, c, k in zip(keys, clock, actor, strict=True):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, p, w, gun, kind, _ = log[lo:hi].T
        dt = tick - c
        valid = (kind == 1) & (gun == 1) & (dt > 0) & (p >= 0) & (p < 10) & (w >= 0) & (w < 10) & (p // 5 != w // 5)
        ret = dt[valid & (w == k)].min(initial=999)
        extra = dt[valid & (p == k)].min(initial=999)
        rows.append([ret, extra])
    return np.c_[base, second, ready], np.array(rows).T


def train(x, y, label, tr, te, *, contest=False):
    # Identical initializations across direct, auxiliary and conditional heads.
    torch.manual_seed(160)
    a = x[tr]
    b = y[tr]
    z = label[tr]
    params = []

    def weight(m, n):
        w = torch.randn(16, m, n, device=x.device) * (0.5 / m**0.5)
        if contest:
            w = torch.cat([w, w[:8]], 0)
        params.append(w.requires_grad_())
        return w

    hidden = weight(x.shape[1], 16)
    out = weight(17, 9)
    with torch.no_grad():
        for v in params:
            v[8:16].copy_(v[:8])
    opt = torch.optim.Adam(params, lr=0.025)

    def forward(u):
        h = torch.tanh(u @ hidden)
        return torch.cat([h, torch.ones_like(h[:, :, :1])], 2) @ out

    for _ in range(45):
        q = forward(a)
        main = F.binary_cross_entropy_with_logits(q[:, :, 0], b.expand(q.shape[0], -1), reduction="none")
        aux = -(q[:, :, 1:5].log_softmax(2) * z).sum(2)
        cond = F.binary_cross_entropy_with_logits((q[:, :, 5:] * z).sum(2), b.expand(q.shape[0], -1), reduction="none")
        loss = main.clone()
        loss[8:] += 0.5 * (aux[8:] + cond[8:])
        if contest:
            loss[16:] = main[16:] + 0.5 * aux[16:]
        opt.zero_grad()
        loss.mean(1).sum().backward()
        opt.step()
    with torch.no_grad():
        q = forward(x[te])
        if contest:
            aux_only = q[16:, :, 0].sigmoid().mean(0)
            q = q[:16]
        branch = q[8:, :, 1:5].softmax(2)
        mix = (branch * q[8:, :, 5:].sigmoid()).sum(2)
        if contest:
            return (
                torch.vstack(
                    [
                        q[:8, :, 0].sigmoid().mean(0),
                        aux_only,
                        q[8:, :, 0].sigmoid().mean(0),
                        mix.mean(0),
                        branch.mean(0).T,
                    ]
                )
                .cpu()
                .numpy()
            )
        return (
            torch.stack(
                [
                    q[:8, :, 0].sigmoid().mean(0),
                    q[8:, :, 0].sigmoid().mean(0),
                    mix.mean(0),
                    branch[:, :, [1, 3]].sum(2).mean(0),
                ]
            )
            .cpu()
            .numpy()
        )


def run():
    d, k, delay, _, (features, (ret, extra)), _ = readout(targets)
    assert not ((ret <= 192) & (extra <= 192) & (extra >= ret)).any()
    np.testing.assert_array_equal(delay <= 64, ret <= 64)
    y = d.win.to_numpy() == (k < 5)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    denom = boot(np.ones(len(y)))

    def gpu(v):
        return torch.as_tensor(v, device="cuda", dtype=torch.float32)

    rows = []
    for horizon in [64, 192]:
        label = (ret <= horizon).astype(int) + 2 * (extra <= horizon)
        print(horizon, np.bincount(label), np.bincount(label, weights=y), sum((ret == extra) & (ret <= horizon)))
        for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
            preds = np.full((4, len(d)), np.nan)
            for f in np.unique(fold):
                te = fold == f
                tr = ~np.isin(s, s[te])
                if split == "team":
                    tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
                assert tr.any() and not (tr & te).any()
                preds[:, te] = train(gpu(features), gpu(y), gpu(np.eye(4)[label]), gpu(tr).bool(), gpu(te).bool())
            assert np.isfinite(preds).all()
            for m, ref in [(0, 0), (1, 0), (2, 0), (2, 1), (3, 3)]:
                names = ["direct", "aux", "mix", "return"]
                target = y if m != 3 else ret <= horizon
                p = preds[m]
                loss = (p - target) ** 2
                diff = loss - (preds[ref] - target) ** 2
                lo, hi = np.quantile(boot(diff) / denom, [0.025, 0.975])
                call = p >= 0.5
                hit = call & target
                rows.append(
                    dict(
                        ticks=horizon,
                        split=split,
                        model=names[m],
                        ref=names[ref],
                        brier=loss.mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        n=len(d),
                        events=target.sum(),
                        calls=call.sum(),
                        expected=p[call].sum(),
                        hits=hit.sum(),
                        lead=np.median(ret[hit]) if m == 3 else np.nan,
                    )
                )
    df = pd.DataFrame(rows)
    np.testing.assert_allclose(
        df[df.model == "direct"].brier.to_numpy().reshape(2, 3)[0],
        df[df.model == "direct"].brier.to_numpy().reshape(2, 3)[1],
    )
    print(df.to_string(index=False))
    df.to_csv(OUT / "worldrelaycost16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
