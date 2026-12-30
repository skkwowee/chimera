"""Shared sightline supervision versus explicit sightline predictions. Development only."""

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from worldopenhandoff16 import OUT, main


def compare(d, now, age, k, stop, e, a, b, eligible, new, base, probes):
    n = len(d)
    hp = now[:, :, 5] / 100
    live = hp > 0
    same = np.arange(10) // 5 == k[:, None] // 5
    assert len(e) == 40 * n and eligible.sum() == 68981
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    victim = np.zeros((n, 10))
    for h, (row, t, plant) in enumerate(zip(d.trigger_row, d.trigger_tick, d.trigger_plant, strict=True)):
        if stop[h] > 320 or t + stop[h] >= plant:
            continue
        lo, hi = np.searchsorted(events[:, 0], [row, row + 1])
        _, tick, _, v, _, kind, _ = events[lo:hi].T
        use = (kind == 1) & (tick == t + stop[h]) & (v >= 0) & (v < 10)
        victim[h, v[use]] = 1
    assert not victim[~live].any()
    assert victim.any(1).sum() == 1057
    win = d.win.to_numpy() == (k >= 5)
    order = np.argsort(e * 100 + b * 10 + a)
    # Five possible opponents per target, with padding masked out.
    index = np.zeros((n, 10, 5), int)
    valid = np.zeros_like(index, bool)
    group = e[order] * 10 + b[order]
    col = np.arange(len(e)) - np.searchsorted(group, group)
    index[e[order], b[order], col] = order
    valid[e[order], b[order], col] = True

    def tensor(z):
        return torch.as_tensor(z, device="cuda", dtype=torch.float32)

    z = np.c_[base[:, 1:], probes[:, 0, :2].reshape(len(e), -1), hp[e, a], hp[e, b]]
    inputs = tensor(z[index])
    mask = tensor(valid)
    blocked = tensor(valid & eligible[index])
    truth = tensor((new < 99)[index])
    teams = tensor(np.stack([live & same, live & ~same], axis=1))
    actor = tensor(np.stack([hp, same, np.arange(10) == k[:, None], now[:, :, 14].clip(0, 2)], axis=2))
    context = tensor(
        np.column_stack(
            [age / 6400, k >= 5]
            + [
                (now[:, :, c] * m).sum(1) / scale
                for m in (live & same, live & ~same)
                for c, scale in [(5, 100), (6, 100), (7, 5000), (14, 3)]
            ]
        )
    )
    y = tensor(victim)
    w = tensor(win)

    def train(train_idx, mode, seed):
        torch.manual_seed(seed)
        enc = nn.Sequential(nn.Linear(z.shape[1], 12), nn.SiLU()).cuda()
        line = nn.Linear(12, 1).cuda()
        casualty = nn.Linear(17, 1).cuda()
        winner = nn.Linear(44, 1).cuda()
        net = nn.ModuleList([enc, line, casualty, winner])
        opt = torch.optim.AdamW(net.parameters(), lr=0.025, weight_decay=0.05)
        tr = tensor(train_idx)
        for step in range(61):
            hidden = enc(inputs)
            logits = line(hidden).squeeze(-1) - 4
            forecast = logits.sigmoid().detach() * blocked
            peak = (hidden * mask[..., None]).amax(2)
            feature = forecast.sum(2, keepdim=True) * float(mode == "explicit")
            players = torch.cat([actor, peak, feature], 2)
            risk = casualty(players).squeeze(-1) - 2.5
            outcome = winner(torch.cat([context, (teams @ players).flatten(1)], 1)).squeeze(-1)
            if step == 60:
                return [p.detach().sigmoid().cpu().numpy() for p in (logits, risk, outcome)]
            l = bce(logits, truth, weight=blocked * tr[:, None, None], reduction="sum") / tr.sum()
            c = bce(risk, y, weight=teams.sum(1) * tr[:, None], reduction="sum") / tr.sum()
            v = bce(outcome, w, weight=tr, reduction="sum") / tr.sum()
            loss = v + c + float(mode != "direct") * l
            opt.zero_grad()
            loss.backward()
            opt.step()

    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    counts = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        results = {}
        for mode in ("direct", "auxiliary", "explicit"):
            predictions = [np.zeros(tuple(q.shape)) for q in (truth, y, w)]
            for f in np.unique(fold):
                test = fold == f
                train_idx = ~np.isin(series, series[test])
                for seed in (16, 17, 18):
                    for dest, p in zip(predictions, train(train_idx, mode, seed), strict=True):
                        dest[test] += p[test] / 3
            line, risk, outcome = predictions
            results[mode] = dict(casualty=(((risk - victim) ** 2) * live).sum(1) / 9, winner=(outcome - win) ** 2)
            if mode != "direct":
                results[mode]["line"] = (
                    (((line - truth.cpu().numpy()) ** 2) * blocked.cpu().numpy()).sum((1, 2)) / eligible.sum() * n
                )
            print(split, mode, {key: v.mean() for key, v in results[mode].items()})
        for mode, ref in [("auxiliary", "direct"), ("explicit", "direct"), ("explicit", "auxiliary")]:
            for task, baseline in results[ref].items():
                loss = results[mode][task]
                diff = loss - baseline
                sums = np.bincount(ids, weights=diff)
                lo, hi = np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        model=mode,
                        reference=ref,
                        task=task,
                        rounds=n,
                        brier=loss.mean(),
                        baseline=baseline.mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "worldhandoffvalue16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=compare)
