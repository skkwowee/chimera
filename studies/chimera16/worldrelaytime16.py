"""Timing-only damage targets versus fold-local scrambled supervision."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from worldrelaygain16 import OUT, evaluate, motion, run, transfer


def control(train, d, series, win, wt, y, sample, helpers, others, i):
    names = d.pair.str.split("|", regex=False)
    strata = (i < 5) * 100 + others.sum(1) * 10 + helpers.sum(1)

    def collapse(p):
        return np.c_[p[:, :16].sum(1), p[:, 16:32].sum(1), p[:, 32:]]

    truth = collapse(y)
    target = truth.argmax(1)
    models = ["direct", "auxiliary", "timing", "shuffled"]
    rows = []

    def boot(x):
        return np.bincount(series, weights=wt * x, minlength=sample.shape[1])[sample].sum(1)

    for split, fold in [
        ("series", series % 5),
        ("maps", np.unique(d["map"], return_inverse=True)[1]),
        ("teams", np.unique(d.pair, return_inverse=True)[1]),
    ]:
        pred = np.zeros((len(models), len(d), 37))
        changed = total = single = 0
        print(split, len(np.unique(fold)), flush=True)
        for k in np.unique(fold):
            te = fold == k
            tr = ~np.isin(series, series[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert tr.any() and not np.isin(series[tr], series[te]).any()
            labels = target[tr]
            buckets = [np.flatnonzero(strata[tr] == s) for s in np.unique(strata[tr])]
            for seed in [16, 31, 47]:
                rng = np.random.default_rng([seed, int(k)])
                shuffled = labels.copy()
                for ids in buckets:
                    shuffled[ids] = rng.permutation(labels[ids])
                    single += len(ids) == 1
                changed += (labels != shuffled).sum()
                total += len(labels)
                np.testing.assert_array_equal(np.sort(labels), np.sort(shuffled))
                for m, name in enumerate(models):
                    timing = None if m < 2 else torch.as_tensor(labels if m == 2 else shuffled, device="cuda")
                    pred[m, te] += train(seed, name, tr, te, timing) / 3
        np.testing.assert_allclose(pred[:, :, 1:].sum(2), 1, atol=1e-5)
        loss = (pred[:, :, 0] - win) ** 2
        if split == "series":
            np.testing.assert_allclose(np.average(loss[:2], axis=1, weights=wt), [0.13552209, 0.13445898], atol=1e-6)
        for m, name in enumerate(models):
            diff = loss[m] - loss[2]
            low, high = np.quantile(boot(diff) / boot(1), [0.025, 0.975])
            dl, dh = np.quantile(boot(loss[m] - loss[0]) / boot(1), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=name,
                    brier=np.average(loss[m], weights=wt),
                    minus_timing=np.average(diff, weights=wt),
                    low=low,
                    high=high,
                    minus_direct=np.average(loss[m] - loss[0], weights=wt),
                    direct_low=dl,
                    direct_high=dh,
                    timing_brier=np.average(((collapse(pred[m, :, 1:]) - truth) ** 2).sum(1), weights=wt)
                    if m
                    else np.nan,
                    changed=changed / total,
                    single=single / total,
                )
            )
        print(pd.DataFrame(rows[-4:]).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldrelaytime16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run(partial(evaluate, delayed=partial(motion, transfer=partial(transfer, control=control))))
