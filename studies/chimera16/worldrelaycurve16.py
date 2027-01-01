"""Nested duration control for damage supervision. Development series only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from worldrelaygain16 import OUT, evaluate, motion, run, transfer


def control(train, d, series, win, wt, y, sample, helpers, others, i):
    fold = series % 5
    strata = (i < 5) * 100 + others.sum(1) * 10 + helpers.sum(1)
    truth = np.c_[y[:, :16].sum(1), y[:, 16:32].sum(1), y[:, 32:]].astype(float)
    steps = [10, 20, 30, 40, 50, 60, 75, 90]
    models = ["direct", "auxiliary", "timing", "roster", "global"]

    def curve(tr, te):
        assert not np.isin(series[tr], series[te]).any()
        labels = truth[tr]
        rates = np.average(labels, axis=0, weights=wt[tr])
        prior = np.tile(rates, (tr.sum(), 1))
        roster = prior.copy()
        for s in np.unique(strata[tr]):
            mask = strata[tr] == s
            w = wt[tr][mask]
            roster[mask] = (w @ labels[mask] + 10 * rates) / (w.sum() + 10)
        np.testing.assert_allclose(roster.sum(1), 1)
        targets = [
            None,
            None,
            torch.as_tensor(labels.argmax(1), device="cuda"),
            torch.as_tensor(roster, dtype=torch.float32, device="cuda"),
            torch.as_tensor(prior, dtype=torch.float32, device="cuda"),
        ]
        return np.stack(
            [
                np.mean([train(seed, name, tr, te, target, checkpoints=steps) for seed in [16, 31, 47]], axis=0)
                for name, target in zip(models, targets, strict=True)
            ]
        )

    pred = np.full((len(models), len(steps) + 1, len(d)), np.nan)
    chosen = []
    # Each unordered pair of excluded folds serves both outer/inner directions.
    inner = {}
    for k in range(5):
        for j in range(k + 1, 5):
            held = (fold == k) | (fold == j)
            inner[k, j] = curve(~held, held)
        print("inner", k, flush=True)
    for k in range(5):
        te = fold == k
        cv = np.full((len(models), len(steps), len(d)), np.nan)
        for j in range(5):
            if j == k:
                continue
            both = te | (fold == j)
            cv[:, :, fold == j] = inner[min(k, j), max(k, j)][:, :, fold[both] == j]
        risk = np.average((cv[:, :, ~te] - win[~te]) ** 2, weights=wt[~te], axis=2)
        assert np.isfinite(risk).all()
        select = risk.argmin(1)
        chosen.append(np.array(steps)[select])
        outer = curve(~te, te)
        pred[:, :-1, te] = outer
        pred[:, -1, te] = outer[np.arange(len(models)), select]
        print("outer", k, chosen[-1], flush=True)
    assert np.isfinite(pred).all()
    loss = (pred - win) ** 2
    np.testing.assert_allclose(
        np.average(loss[:3, 5], weights=wt, axis=1), [0.13552209, 0.13445898, 0.1344475], atol=2e-6
    )

    def boot(x):
        return np.bincount(series, weights=wt * x, minlength=sample.shape[1])[sample].sum(1)

    rows = []
    for h, step in enumerate([*steps, "nested"]):
        for m, name in enumerate(models):
            row = dict(
                model=name,
                step=step,
                brier=np.average(loss[m, h], weights=wt),
                selected=" ".join(map(str, np.array(chosen)[:, m])) if step == "nested" else "",
            )
            for ref in [0, 2]:
                diff = loss[m, h] - loss[ref, h]
                low, high = np.quantile(boot(diff) / boot(1), [0.025, 0.975])
                row.update(
                    {
                        models[ref] + "_" + key: value
                        for key, value in zip(
                            ["delta", "low", "high"], [np.average(diff, weights=wt), low, high], strict=True
                        )
                    }
                )
            rows.append(row)
    out = pd.DataFrame(rows)
    print(out.pivot(index="step", columns="model", values="brier").to_string())
    print(out.tail(5).to_string(index=False))
    out.to_csv(OUT / "worldrelaycurve16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run(partial(evaluate, delayed=partial(motion, transfer=partial(transfer, control=control))))
