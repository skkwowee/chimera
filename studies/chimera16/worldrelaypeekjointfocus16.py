"""Forecast two distinct allies damaging a specified enemy in the next second."""

import numpy as np
import pandas as pd
import torch
from worldrelaypeekorder16 import OUT, inputs


def labels(d, i, j):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    first = np.full((len(d), 10, 10), 999)
    for u, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, t, a, b, gun, kind, hp = log[lo:hi].T
        dt = t - row.tick
        take = (
            (dt > 0)
            & (dt <= 64)
            & (kind == 0)
            & (gun == 1)
            & (hp > 0)
            & (a >= 0)
            & (a < 10)
            & (b >= 0)
            & (b < 10)
            & (a // 5 != b // 5)
        )
        np.minimum.at(first[u], (a[take], b[take]), dt[take])
    r = np.arange(len(d))[:, None]
    stamp = first[r, i, j]
    _, left, right = np.where((j[:, :, None] == j[:, None, :]) & (i[:, :, None] < i[:, None, :]))
    left, right = [v.reshape(len(d), 70) for v in (left, right)]
    assert (j[r, left] == j[r, right]).all()
    assert (i[r, left] // 5 == i[r, right] // 5).all()
    return stamp, left, right


def logistic(x, y, masks):
    x = torch.as_tensor(x, device="cuda", dtype=torch.float64)
    y = torch.as_tensor(y, device="cuda", dtype=torch.float64)
    out = torch.zeros_like(y)
    reg = torch.eye(x.shape[-1], device="cuda", dtype=x.dtype) * 2
    reg[0, 0] = 0
    for tr, te in masks:
        a = x[tr].flatten(0, 1)
        b = y[tr].flatten()
        beta = reg[:, 0].clone()
        beta[0] = torch.logit(b.mean().clamp(0.00001, 0.99))
        for _ in range(60):
            p = (a @ beta).sigmoid()
            step = torch.linalg.solve(a.T @ (a * (p * (1 - p))[:, None]) + reg, a.T @ (p - b) + reg @ beta)
            beta -= step / step.abs().max().clamp(min=1)
            if step.abs().max().item() < 1e-6:
                break
        assert step.abs().max().item() < 1e-5
        out[te] = (x[te] @ beta).sigmoid()
    assert ((out > 0) & (out < 1)).all()
    return out.cpu().numpy()


def main():
    d, _, s, teams, pair, _, features, i, j = inputs()
    r = np.arange(len(d))[:, None]
    stamp, l, h = labels(d, i, j)
    hit = stamp <= 64
    first = np.minimum(stamp[r, l], stamp[r, h])
    second = np.maximum(stamp[r, l], stamp[r, h])
    y = second <= 64
    print(len(d), hit.sum(), y.sum(), y.any(1).sum(), (y & (first == second)).sum())
    assert y.sum() > 0
    z = features["access"][:, :40]
    a, b = z[r, l], z[r, h]
    mean = (a + b) / 2
    joint = np.concatenate([mean, abs(a - b)[:, :, [4, 5, 6, 7, 8, 9, 10, 17, 18]]], 2)
    s = np.unique(s, return_inverse=True)[1]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[draws].sum(1)

    rows = []
    calls = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        p = logistic(z, hit, masks)
        bank = dict(product=p[r, l] * p[r, h], mean=logistic(mean, y, masks), joint=logistic(joint, y, masks))
        for key, prob in bank.items():
            ll = -np.where(y, np.log(prob), np.log1p(-prob))
            if key == "product":
                ref = ll
            change = (ll - ref).mean(1)
            low, high = np.quantile(boot(change) / boot(np.ones(len(d))), [0.025, 0.975])
            ratio = boot(y.sum(1)) / boot(prob.sum(1))
            rows.append(
                dict(
                    split=name,
                    model=key,
                    rounds=len(d),
                    triples=y.size,
                    events=y.sum(),
                    positive_rounds=y.any(1).sum(),
                    ties=(y & (first == second)).sum(),
                    individual=hit.sum(),
                    expected_individual=p.sum(),
                    expected=prob.sum(),
                    oe_low=np.quantile(ratio, 0.025),
                    oe_high=np.quantile(ratio, 0.975),
                    brier=((prob - y) ** 2).mean(),
                    logloss=ll.mean(),
                    delta=change.mean(),
                    low=low,
                    high=high,
                )
            )
            u = np.argsort(-prob.max(1))[:50]
            v = prob[u].argmax(1)
            ok = y[u, v]
            calls.append(
                dict(
                    split=name,
                    model=key,
                    correct=ok.sum(),
                    false=50 - ok.sum(),
                    mean_prob=prob[u, v].mean(),
                    coverage=ok.sum() / y.any(1).sum(),
                    first_ms=np.median(first[u, v][ok]) * 1000 / 64 if ok.any() else np.nan,
                    second_ms=np.median(second[u, v][ok]) * 1000 / 64 if ok.any() else np.nan,
                )
            )
        print(name, rows[-1], flush=True)
    for key, data in [("scores", rows), ("calls", calls)]:
        table = pd.DataFrame(data)
        print(table.to_string(index=False))
        table.to_csv(OUT / f"worldrelaypeekjointfocus16_{key}.csv", index=False)


if __name__ == "__main__":
    main()
