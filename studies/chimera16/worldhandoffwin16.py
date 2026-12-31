"""Do cross-fitted exchange and handoff forecasts help round outcome? Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldassistvalue16 import train
from worldpairstage16 import OUT, labels, run, stages
from worldpreaim16 import fit


def study(d, x, u, i, delay, actor, enemy, ids, sample, order, split, masks, *, now, k, age, cache, rows):
    if not cache:
        cache.extend(labels(d, actor, delay, enemy))
    last, y, first, _ = cache
    n = len(d)
    # The team of the fallen player is T when the shooter is CT. d.win is T win.
    win = (d.win.to_numpy() == (k >= 5)).astype(float)
    np.testing.assert_array_equal(win[u], d.win.to_numpy()[u] == (i < 5))
    ally = (now[:, :, 5] > 0) & ~enemy
    features = [k >= 5, (age + 32) / 6400]
    for side in (enemy, ally):
        features.extend(
            [side.sum(1)]
            + [(side * now[:, :, j]).sum(1) / scale for j, scale in [(5, 100), (6, 100), (7, 5000), (14, 3)]]
        )
    state = np.column_stack(features)
    mx = np.zeros((n, x.shape[1]))
    total = np.zeros_like(mx)
    np.maximum.at(mx, u, x)
    np.add.at(total, u, x)
    cols = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    raw = np.c_[state, mx[:, cols], total[:, cols] / enemy.sum(1)[:, None]]
    event = np.where(y == 10, 0, 1 + (first != y).astype(int))
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    weight = 1 / np.bincount(rounds)[rounds]
    names = ["state", "ridge", "exchange", "trade", "handoff", "swap", "compact", "direct", "aux", "stack", "stack_aux"]
    extra = ["weighted", "weighted_ridge", "weighted_stage", "context", "context_swap"]
    balance = enemy.sum(1) - ally.sum(1)
    flags = np.c_[balance == -1, balance == 0, balance > 0]
    pred = {name: np.full(n, np.nan) for name in names + extra}
    for tr, te in masks:
        nested = [(tr, ~tr)] + [(tr & (ids % 3 != f), tr & (ids % 3 == f)) for f in range(3)]
        assert np.all(np.sum([v for _, v in nested], axis=0) == 1)
        assert all(a.any() and v.any() and not np.intersect1d(ids[a], ids[v]).size for a, v in nested)
        p, wrong = stages(x, u, i, y, first, enemy & ~last, nested, enemy, forecast_only=True)
        for name, z in dict(
            state=state,
            ridge=raw,
            exchange=np.c_[raw, p[:, 0]],
            trade=np.c_[raw, p[:, :2]],
            handoff=np.c_[raw, p],
            swap=np.c_[raw, wrong],
            compact=np.c_[state, p],
        ).items():
            pred[name][te] = fit(np.c_[np.ones(n), z], win, None, ids, masks=[(tr, te)])[te]
        for key, z in zip(
            extra,
            [
                state,
                raw,
                np.c_[raw, p],
                np.c_[raw, p, flags, flags * p[:, 1, None]],
                np.c_[raw, wrong, flags, flags * wrong[:, 1, None]],
            ],
            strict=True,
        ):
            pred[key][te] = fit(np.c_[np.ones(n), z], win, None, ids, masks=[(tr, te)], sample_weight=weight)[te]
        result = train(raw, p, win, event, tr, te)
        for name, score in zip(names[-4:], result.T, strict=True):
            pred[name][te] = score
    assert all(np.isfinite(v).all() for v in pred.values())
    pairs = [
        ("state", "state"),
        ("weighted", "state"),
        ("weighted_ridge", "weighted"),
        ("weighted_stage", "weighted_ridge"),
        ("context", "weighted_stage"),
        ("context", "context_swap"),
        ("context_swap", "weighted_ridge"),
        ("context", "weighted"),
        ("ridge", "state"),
        ("exchange", "ridge"),
        ("trade", "exchange"),
        ("handoff", "trade"),
        ("handoff", "ridge"),
        ("handoff", "swap"),
        ("swap", "ridge"),
        ("compact", "state"),
        ("compact", "ridge"),
        ("direct", "ridge"),
        ("aux", "direct"),
        ("stack", "direct"),
        ("stack_aux", "aux"),
        ("stack_aux", "stack"),
        ("stack_aux", "handoff"),
    ]
    balance = enemy.sum(1) - ally.sum(1)
    for group, mask in dict(
        all=np.ones(n, bool), down_one=balance == -1, even=balance == 0, ahead=balance > 0, behind=balance < -1
    ).items():
        wt = weight * mask
        count = np.bincount(ids, weights=wt)
        for name, ref in pairs:
            loss = (pred[name] - win) ** 2
            diff = loss - (pred[ref] - win) ** 2
            sums = np.bincount(ids, weights=wt * diff)
            lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    group=group,
                    n=mask.sum(),
                    rounds=len(np.unique(rounds[mask])),
                    model=name,
                    ref=ref,
                    brier=np.average(loss, weights=wt),
                    delta=np.average(diff, weights=wt),
                    low=lo,
                    high=hi,
                    expected=np.average(pred[name], weights=wt),
                    observed=np.average(win, weights=wt),
                )
            )
    print(split, flush=True)


if __name__ == "__main__":
    rows = []
    run(extension=partial(study, cache=[], rows=rows), include_state=True)
    pd.DataFrame(rows).to_csv(OUT / "worldhandoffwin16_scores.csv", index=False, float_format="%.10f")
