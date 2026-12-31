"""Do cross-fitted helper forecasts improve winner Brier? Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from worldassistboth16 import main, study
from worldassistclock16 import OUT, joint


def train(x, p, win, event, tr, te, *, direct_seeds=False):
    # Matched input dimensions and initialization. Only stacked models see p.
    raw = np.c_[x, p]
    z = (raw - raw[tr].mean(0)) / raw[tr].std(0).clip(0.025)
    a = torch.as_tensor(z.clip(-5, 5), device="cuda", dtype=torch.float32)
    y = torch.as_tensor(win[tr], device="cuda", dtype=torch.float32)
    e = torch.as_tensor(event[tr], device="cuda", dtype=torch.long)
    out = []
    for seed in (16, 17, 18):
        scores = []
        for stack, aux in ((False, False), (False, True), (True, False), (True, True)):
            if direct_seeds and (stack or aux):
                continue
            torch.manual_seed(seed)
            data = a.clone()
            if not stack:
                data[:, -p.shape[1] :] = 0
            model = torch.nn.Sequential(
                torch.nn.Linear(data.shape[1], 32), torch.nn.SiLU(), torch.nn.Linear(32, 4)
            ).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.05)
            features = data[tr]
            for _ in range(32):
                logits = model(features)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0], y)
                if aux:
                    loss = loss + 0.25 * torch.nn.functional.cross_entropy(logits[:, 1:], e)
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                scores.append(model(data[te])[:, 0].sigmoid().cpu().numpy())
        out.append(scores)
    if direct_seeds:
        return np.asarray(out)[:, 0].T
    return np.mean(out, axis=0).T


def value(d, u, i, z, y, wait, now, b, age, *, extension=None):
    n = len(d)
    side = b >= 5
    win = (d.win.to_numpy() == side).astype(float)
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    w = 1 / np.bincount(rounds)[rounds]
    live = now[:, :, 5] > 0
    ours = np.arange(10) // 5 != b[:, None] // 5
    state = [side, age / 6400]
    for team in (ours, ~ours):
        use = live & team
        state.extend(
            [use.sum(1)] + [(use * now[:, :, j]).sum(1) / s for j, s in [(5, 100), (6, 100), (7, 5000), (14, 3)]]
        )
    pooled = np.full((n, z.shape[1]), -np.inf)
    np.maximum.at(pooled, u, z)
    avg = np.zeros_like(pooled)
    np.add.at(avg, u, z)
    x = np.c_[np.column_stack(state), pooled, avg / np.bincount(u)[:, None]]
    assert np.isfinite(x).all()
    event = np.where(y < 10, 1 + (wait >= 32), 0)
    assert (event == 2).sum() == 350

    def transition(mask, fold):
        use = mask[u]
        idx = np.cumsum(mask) - 1
        return joint(z[use], idx[u[use]], i[use], y[mask], series[mask], fold[mask])

    def summary(p, mask):
        return np.c_[1 - p[:, 10], p[:, :10].max(1), (p[:, :10] * now[mask, :, 5]).sum(1) / 100]

    rows = []
    count = np.bincount(ids, weights=w)
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
    if extension is not None:
        return extension(d, u, i, z, y, x, win, series, ids, w, count, sample, transition, summary)
    names = ["direct", "aux", "stack", "combined"]
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        allrows = np.ones(n, bool)
        outer = transition(allrows, fold)
        pred = np.full((n, 4), np.nan)
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(series, series[te])
            assert not (tr & te).any()
            inner = transition(tr, ids % 3)
            p = np.zeros((n, 3))
            p[tr] = summary(inner, tr)
            p[te] = summary(outer[te], te)
            pred[te] = train(x, p, win, event, tr, te)
        assert np.isfinite(pred).all()
        loss = (pred - win[:, None]) ** 2
        for j, k in [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (2, 1)]:
            diff = loss[:, j] - loss[:, k]
            sums = np.bincount(ids, weights=w * diff)
            lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=names[j],
                    ref=names[k],
                    injuries=n,
                    rounds=len(np.unique(rounds)),
                    brier=np.average(loss[:, j], weights=w),
                    delta=np.average(diff, weights=w),
                    low=lo,
                    high=hi,
                    injury_delta=diff.mean(),
                    expected=pred[:, j].mean(),
                    observed=win.mean(),
                    helper_loss=-np.log(outer[np.arange(n), y]).mean(),
                )
            )
        print(split, rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldassistvalue16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=partial(study, value=value), motion=True)
