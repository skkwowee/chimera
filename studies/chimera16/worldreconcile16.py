"""Compare joint forecasts with repairs of separately fitted marginals. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldrepeatwin16 import OUT, evaluate, fit, joint, main


def repair(trade, repeat):
    p = np.c_[trade[:, :10], repeat[:, :10]]
    total = p.sum(1)
    scaled = np.c_[p / np.maximum(total[:, None], 1), np.maximum(1 - total, 0)]
    # Treat the separate logits as scores sharing a single residual intercept.
    odds = np.c_[trade[:, :10] / trade[:, 10, None], repeat[:, :10] / repeat[:, 10, None], np.ones(len(p))]
    odds /= odds.sum(1, keepdims=True)
    for q in (scaled, odds):
        np.testing.assert_allclose(q.sum(1), 1)
        assert (q >= 0).all()
    return scaled, odds, total


def compare(rows, split, fold, series, z, g, a, target, solo, p, flags, state, mix, pred, win, hp, number):
    second = np.where((target >= 10) & (target < 20), target - 10, 10)
    repeat = joint(z, g, a, second, series, fold)
    scaled, odds, total = repair(solo, repeat)
    extra = np.c_[state, hp / 100, hp <= 25, number[0] == 1, number[1] == 1, number[0] == number[1]]
    base = fit(extra, win, fold, series)
    outcomes = dict(state=pred["state"], resource=base)
    weights = dict(joint=p, scaled=scaled, odds=odds)
    for name, q in weights.items():
        outcomes[name] = mix(flags, q, target, base=state)
        outcomes["resource_" + name] = mix(flags, q, target, base=extra)
    np.testing.assert_allclose(outcomes["joint"], pred["state_both"])
    runs = [
        ("joint", "state"),
        ("scaled", "joint"),
        ("odds", "joint"),
        ("resource", "state"),
        ("resource_joint", "resource"),
        ("resource_joint", "joint"),
        ("resource_scaled", "resource_joint"),
        ("resource_odds", "resource_joint"),
    ]
    for name, features in dict(
        health=extra[:, :-3],
        numbers=np.c_[state, extra[:, -3:]],
        parity=np.c_[state, extra[:, -1]],
        last=np.c_[state, extra[:, -3:-1]],
    ).items():
        outcomes[name] = mix(flags, p, target, base=features)
        runs.extend([(name, "joint"), (name, "resource_joint")])
    groups = dict(
        all=total >= 0,
        conflict=total > 1,
        compatible=total <= 1,
        low_hp=hp <= 25,
        higher_hp=hp > 25,
        behind=number[0] < number[1],
        even=number[0] == number[1],
        ahead=number[0] > number[1],
    )
    for group, m in groups.items():
        ids = np.unique(series[m], return_inverse=True)[1]
        counts = np.bincount(ids)
        samples = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
        for name, ref in runs:
            v = outcomes[name]
            err = (v - win) ** 2
            diff = (err - (outcomes[ref] - win) ** 2)[m]
            sums = np.bincount(ids, weights=diff)
            lo, hi = np.quantile(sums[samples].sum(1) / counts[samples].sum(1), [0.025, 0.975])
            q = weights.get(name)
            row = dict(
                split=split,
                group=group,
                model=name,
                ref=ref,
                n=m.sum(),
                series=len(counts),
                wins=win[m].sum(),
                expected=v[m].sum(),
                brier=err[m].mean(),
                delta=diff.mean(),
                low=lo,
                high=hi,
                logloss=-np.log(np.where(win[m], v[m], 1 - v[m])).mean(),
                residual=(target[m] == 20).sum(),
            )
            if q is not None:
                event = np.c_[q[:, :10].sum(1), q[:, 10:20].sum(1), q[:, 20]]
                actual = np.eye(3)[target // 10]
                row.update(
                    event_brier=((event[m] - actual[m]) ** 2).sum(1).mean(),
                    expected_residual=q[m, 20].sum(),
                    zero_actual=(event[m, target[m] // 10] == 0).sum(),
                )
            rows.append(row)


if __name__ == "__main__":
    rows = []
    main(extension=partial(evaluate, audit=partial(compare, rows)), with_state=True)
    pd.DataFrame(rows).to_csv(OUT / "worldreconcile16_scores.csv", index=False, float_format="%.10f")
