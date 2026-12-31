"""Forecast a helper kill followed by a return kill within five seconds. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from worldassistvalue16 import OUT, main, study, train, value
from worldpreaim16 import degrees, fit, rays


def setup(d, u, i, z, y, wait, now, b, age):
    wall, smoke = rays(d, now, age / 64)
    ready = wall & ~smoke & (now[:, :, 14, None] < 0.1)
    slot = np.arange(10)
    opp = (now[u, :, 5] > 0) & (slot // 5 == b[u, None] // 5) & (slot != b[u, None])
    close = np.exp(-np.linalg.norm(now[u, :, :3] - now[u, i, None, :3], axis=2) / 600) * opp
    seen = ready[u, :, i] & opp
    aim = np.exp(-degrees(now)[u, :, i] / 16) * seen
    risk = np.c_[np.ones(len(u)), now[u, i, 5] / 100, opp.sum(1) / 4, close.max(1), seen.sum(1), aim.max(1)]
    return value(d, u, i, z, y, wait, now, b, age, extension=partial(evaluate, risk=risk))


def correct(base, features, win, tr, te):
    def gpu(x):
        return torch.as_tensor(x, dtype=torch.float64, device="cuda")

    x = gpu((features - features[tr].mean(0)) / features[tr].std(0).clip(0.005))
    offset = torch.logit(gpu(base).clamp(1e-6, 1 - 1e-6))
    a = x[tr]
    target = gpu(win[tr, None])
    beta = gpu(np.zeros((x.shape[1], 3)))
    for _ in range(12):
        p = torch.sigmoid(offset[tr] + a @ beta)
        grad = a.T @ (p - target) + 100 * beta
        hess = torch.einsum("ni,nj,nk->kij", a, a, p * (1 - p)) + 100 * torch.eye(a.shape[1], device="cuda")
        beta -= torch.linalg.solve(hess, grad.T.unsqueeze(-1)).squeeze(-1).T
    assert grad.abs().max().item() < 1e-5
    return torch.sigmoid(offset[te] + x[te] @ beta).cpu().numpy()


def evaluate(d, u, i, z, y, x, win, series, ids, w, count, sample, transition, summary, *, risk):
    n = len(d)
    fatal = d.helper_fatal.to_numpy()
    delay = d.trade_delay.to_numpy()
    trade = (delay > 0) & (delay <= 320)
    assert fatal.sum() == 411 and (fatal[trade]).all()
    print("trades, rapid, simultaneous", trade.sum(), (trade & (delay <= 64)).sum(), (delay == 0).sum(), flush=True)
    chosen = i == y[u]
    # Give every direct model the same threat information.
    pool = np.zeros((n, risk.shape[1]))
    np.maximum.at(pool, u, risk)
    x = np.c_[x, pool[:, 1:]]

    def predict(mask, fold):
        p = transition(mask, fold)
        edge = mask[u]
        r = u[edge]
        idx = (np.cumsum(mask) - 1)[r]
        masks = []
        for f in np.unique(fold[mask]):
            test = fold[r] == f
            tr = chosen[edge] & ~np.isin(series[r], series[r[test]])
            masks.append((tr, test))
        kill = fit(z[edge][:, [0, 3]], fatal[r], fold[r], series[r], masks=masks)
        replies = fit(risk[edge], trade[r], fold[r], series[r], masks=[(tr & fatal[r], te) for tr, te in masks])
        mass = p[idx, i[edge]] * kill
        prob = np.c_[np.bincount(idx, weights=mass), np.bincount(idx, weights=mass * replies)]
        assert (prob[:, 1] <= prob[:, 0]).all()
        return prob

    def direct(tr, te):
        return train(x, np.zeros((n, 4)), win, trade, tr, te, direct_seeds=True)

    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        outer = predict(np.ones(n, bool), fold)
        scores = np.full((n, 3, 3), np.nan)
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(series, series[te])
            base = np.full((n, 3), 0.5)
            base[te] = direct(tr, te)
            inner = ids % 3
            for k in range(3):
                sub = tr & (inner == k)
                base[sub] = direct(tr & ~sub, sub)
            p = np.zeros_like(outer)
            p[te] = outer[te]
            p[tr] = predict(tr, inner)
            scores[te, 0] = base[te]
            for j in (1, 2):
                scores[te, j] = correct(base, p[:, :j], win, tr, te)
        assert np.isfinite(scores).all()
        names = ["direct", "kill", "trade"]
        for seed, pr in [("mean", scores.mean(2))] + [(str(16 + k), scores[:, :, k]) for k in range(3)]:
            loss = (pr - win[:, None]) ** 2
            for j, k in [(0, 0), (1, 0), (2, 0), (2, 1)]:
                diff = loss[:, j] - loss[:, k]
                sums = np.bincount(ids, weights=w * diff)
                lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        seed=seed,
                        model=names[j],
                        ref=names[k],
                        brier=np.average(loss[:, j], weights=w),
                        delta=np.average(diff, weights=w),
                        low=lo,
                        high=hi,
                        kills=fatal.sum(),
                        trades=trade.sum(),
                        rapid=(trade & (delay <= 64)).sum(),
                        same=(delay == 0).sum(),
                        predicted=outer[:, 1].sum(),
                        trade_brier=np.mean((outer[:, 1] - trade) ** 2),
                    )
                )
        print(split, rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldassistreturn16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=partial(study, value=setup), motion=True)
