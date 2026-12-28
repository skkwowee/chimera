"""After a teammate dies, predict discharge and damage to the killer. Development only."""

import argparse

import numpy as np
import pandas as pd
import torch
from competition16 import degrees
from crocoitefeedraw16 import OFF, ROOT
from history16 import OUT, development
from recoverfield16 import rays


def load(delay=8):
    assert delay in (8, 16, 24, 32)
    d = development()[0]
    parts = []
    for (series, demo), ids in d.groupby(["series", "demo"]).indices.items():
        with np.load(ROOT / f"{series}_{demo}.npz") as z:
            assert np.isin(z["r"], ids).all()
            parts.append(
                [z[k] for k in ("r", "t", "p", "w", "start", "remaining", "plant")]
                + [z["x"][:, (OFF >= 0) & (delay >= OFF)]]
            )
    r, t, k, w, start, left, plant, x = [np.concatenate(v) for v in zip(*parts, strict=True)]
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    assert (np.diff(log[:, 0]) >= 0).all()
    eligible = (
        (left > delay)
        & (plant > t + delay)
        & (x[np.arange(len(r)), -1, k, 5] > 0)
        & (x[np.arange(len(r)), 0, w, 5] == 0)
    )
    m = np.flatnonzero(eligible)
    shots = np.zeros((len(m), 10, 5), bool)
    for b, a in enumerate(m):
        lo, hi = np.searchsorted(log[:, 0], [r[a], r[a] + 1])
        _, stamp, src, dst, gun, kind, hp = log[lo:hi].T
        dt = stamp - t[a]
        if ((kind == 1) & (dt >= 0) & (dt <= delay)).sum() != 1:
            eligible[a] = False
            continue
        fire = (kind == 2) & (gun == 1)
        hit = (kind == 0) & (gun == 1) & (dst == k[a]) & (hp > 0)
        for col, take in enumerate(
            [
                fire & (dt >= delay - 23) & (dt <= delay),
                fire & (dt > delay) & (dt <= delay + 8),
                fire & (dt > delay) & (dt <= delay + 16),
                hit & (dt > delay) & (dt <= delay + 16),
                (kind == 1) & (dst == k[a]) & (dt > delay) & (dt <= delay + 16),
            ]
        ):
            shots[b, src[take & (src >= 0) & (src < 10)], col] = True
    q = np.flatnonzero(eligible)
    assert len(np.unique(np.c_[r[q], t[q]], axis=0)) == len(q)
    return d.iloc[r[q]].reset_index(drop=True), x[q, 0], x[q, -1], k[q], t[q] - start[q], shots[eligible[m]], x[q, 1:-1]


def fit(x, y, fold, series, *, masks=None, coefficients=False, sample_weight=None):
    # Series-disjoint ridge logistic fits on CUDA.
    a = torch.as_tensor(x, device="cuda", dtype=torch.float64)
    b = torch.as_tensor(y, device="cuda", dtype=a.dtype)
    pred = np.full(len(y), np.nan)
    if coefficients:
        co = np.full(x.shape, np.nan)
    if masks is None:
        masks = [(~np.isin(series, series[fold == f]), fold == f) for f in np.unique(fold)]
    for train, test in masks:
        assert not np.isin(series[train], series[test]).any()
        assert np.isnan(pred[test]).all()
        assert train.any() and not (train & test).any()
        z = a[train]
        v = b[train]
        scale = 1.0
        if sample_weight is not None:
            scale = torch.as_tensor(sample_weight[train], device=a.device, dtype=a.dtype)
            scale = scale / scale.mean()
        reg = torch.eye(z.shape[1], device=a.device, dtype=a.dtype) * 2
        reg[0, 0] = 0.01
        beta = torch.zeros_like(reg[0])
        for _ in range(20):
            p = torch.sigmoid(z @ beta)
            step = torch.linalg.solve(
                z.T @ ((scale * p * (1 - p))[:, None] * z) + reg, z.T @ (scale * (p - v)) + reg @ beta
            )
            beta -= step
            if step.abs().max().item() < 1e-7:
                break
        assert step.abs().max().item() < 1e-6
        pred[test] = torch.sigmoid(a[test] @ beta).cpu().numpy()
        if coefficients:
            co[test] = beta.cpu().numpy()
    return (pred, co) if coefficients else pred


def evaluate(delay):
    d, old, new, k, age, shots, middle = load(delay)
    print("triggers", len(k), flush=True)
    wall, fog = rays(d, old, age / 64)
    end, smoke = rays(d, new, (age + delay) / 64)
    u, i = np.where((new[:, :, 5] > 0) & (old[:, :, 5] > 0) & (np.arange(10) // 5 != k[:, None] // 5))
    j = k[u]
    a = degrees(old)[u, i, j]
    b = degrees(new)[u, i, j]
    prior, quick, fire, hit, trade = shots[u, i].T
    opening = (
        ~wall[u, i, j] & end[u, i, j] & ~fog[u, i, j] & ~smoke[u, i, j] & (old[u, i, 14] < 0.1) & (new[u, i, 14] < 0.1)
    )
    # Require blocked geometry at every earlier sampled tick.
    for h in range(middle.shape[1]):
        pose = middle[:, h]
        visible, _ = rays(d, pose, (age + 8 * (h + 1)) / 64)
        opening &= ~visible[u, i, j] & (pose[u, i, 5] > 0) & (pose[u, j, 5] > 0)
    silent = opening & ~prior
    ready = end[u, i, j] & ~smoke[u, i, j] & (new[u, i, 14] < 0.1)
    start = wall[u, i, j] & ~fog[u, i, j] & (old[u, i, 14] < 0.1)
    series = d.series.to_numpy()[u]
    series_fold = np.unique(series, return_inverse=True)[1] % 5
    me = new[u, i]
    dist = np.linalg.norm(me[:, :3] - new[u, j, :3], axis=1)
    speed = np.linalg.norm(me[:, :2] - old[u, i, :2], axis=1)
    other = (np.arange(10) // 5 != i[:, None] // 5) & (np.arange(10) != j[:, None])
    alternatives = (end[u, i] & ~smoke[u, i] & other).any(1)
    base = np.c_[
        np.ones(len(i)),
        prior,
        start,
        ready,
        opening,
        prior * ready,
        alternatives,
        me[:, 5] / 100,
        me[:, 8].clip(0, 40) / 40,
        me[:, 9:12],
        me[:, 14].clip(0, 2),
        np.exp(-dist / 600),
        speed / 35,
    ]
    current = np.exp(-b / 16)
    pre = np.exp(-a / 16)
    rows = []
    peer = np.roll(np.arange(len(u)), -1)
    last = np.flatnonzero(np.r_[u[1:] != u[:-1], True])
    peer[last] = np.r_[0, last[:-1] + 1]
    assert (u[peer] == u).all() and (i[peer[silent]] != i[silent]).any()
    swapped = pre[peer]
    maps = np.unique(d["map"].to_numpy()[u], return_inverse=True)[1]
    for split, fold in [("series", series_fold), ("maps", maps)]:
        for outcome, y in dict(quick=quick, fire=fire, hit=hit, trade=trade).items():
            state = np.c_[base, current, current * ready, current * opening]
            scores = {
                name: fit(x, y, fold, series)
                for name, x in dict(
                    base=base,
                    pre=np.c_[base, pre, pre * ready, pre * opening],
                    current=state,
                    swap=np.c_[state, swapped, swapped * ready, swapped * opening],
                    both=np.c_[state, pre, pre * ready, pre * opening],
                ).items()
            }
            for group, take in dict(
                all=np.ones(len(i), bool),
                opening=opening,
                silent=silent,
                aligned=silent & (a <= 10),
                wide=silent & (a > 10),
                burst=opening & prior,
                steady=start & ready & ~prior,
            ).items():
                g = np.unique(series[take], return_inverse=True)[1]
                n = np.bincount(g)
                samples = np.random.default_rng(16).integers(len(n), size=(3000, len(n)))
                for model, p in scores.items():
                    ref = "current" if model in ("both", "swap") else "base"
                    err = (p - y) ** 2
                    diff = (err - (scores[ref] - y) ** 2)[take]
                    total = np.bincount(g, weights=diff)
                    low, high = np.quantile(total[samples].sum(1) / n[samples].sum(1), [0.025, 0.975])
                    call = take & (p >= 0.5)
                    rows.append(
                        dict(
                            split=split,
                            swappable=(take & (i != i[peer])).sum(),
                            outcome=outcome,
                            group=group,
                            model=model,
                            ref=ref,
                            players=take.sum(),
                            series=len(n),
                            events=y[take].sum(),
                            expected=p[take].sum(),
                            calls=call.sum(),
                            false=(call & ~y).sum(),
                            brier=err[take].mean(),
                            delta=diff.mean(),
                            low=low,
                            high=high,
                        )
                    )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true")
    if parser.parse_args().extended:
        frames = [evaluate(t).assign(delay=t) for t in (8, 16, 24, 32)]
        result = pd.concat(frames, ignore_index=True)
        path = OUT / "worldpreaim16_extended.csv"
    else:
        result = evaluate(8)
        path = OUT / "worldpreaim16_response.csv"
    result.to_csv(path, index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
