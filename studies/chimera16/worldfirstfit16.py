"""Round sampling and first eligible vs true opening kill. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldrepeatwin16 import OUT, evaluate, fit, main


def collect(
    bank, mode, weight, split, fold, series, z, g, a, target, solo, p, flags, state, mix, pred, win, hp, number
):
    log = np.c_[state, np.log(number[0]), np.log(number[1])]
    direct = fit(log, win, fold, series, sample_weight=weight)
    mixed = mix(flags, p, target, base=log)
    assert np.isfinite(mixed).all() and np.isfinite(direct).all()
    bank[split, mode] = (win, direct, mixed, p, target)


def run(frame, k, stop, g, a, truth, models, now, age):
    rid = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    count = np.bincount(rid)
    tick = frame.trigger_tick.to_numpy()
    minimum = np.full(len(count), np.inf)
    np.minimum.at(minimum, rid, tick)
    first = tick == minimum[rid]
    assert len(count) == 1778 and (np.bincount(rid[first]) == 1).all()
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    death = log[log[:, 5] == 1]
    start = np.full(death[:, 0].max() + 1, np.inf)
    np.minimum.at(start, death[:, 0], death[:, 1])
    opener = tick == start[frame.trigger_row.to_numpy()]
    assert first[opener].all() and ((now[opener, :, 5] > 0).sum(1) == 9).all()
    weights = dict(trigger=None, round=1 / count[rid], first=first.astype(float))
    bank = {}
    for mode, w in weights.items():
        evaluate(
            frame, k, stop, g, a, truth, models, now, age, audit=partial(collect, bank, mode, w), training_weight=w
        )
        print(mode, first.sum(), opener.sum(), flush=True)
    rows = []
    for split in ["series", "maps"]:
        reference = bank[split, "trigger"][2]
        for score, wt in dict(
            trigger=np.ones(len(frame)), round=weights["round"], first=first, opener=opener, later=first & ~opener
        ).items():
            m = wt > 0
            series = frame.series.to_numpy()[m]
            ids = np.unique(series, return_inverse=True)[1]
            w = wt[m].astype(float)
            totals = np.bincount(ids, weights=w)
            sample = np.random.default_rng(16).integers(len(totals), size=(3000, len(totals)))
            for mode in weights:
                if mode == "first" and score in ("trigger", "round"):
                    continue
                y, direct, mixed, p, target = bank[split, mode]
                err = (mixed - y) ** 2
                for ref, v in dict(direct=direct, trigger_fit=reference).items():
                    diff = (err - (v - y) ** 2)[m]
                    sums = np.bincount(ids, weights=w * diff)
                    lo, hi = np.quantile(sums[sample].sum(1) / totals[sample].sum(1), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            train=mode,
                            score=score,
                            ref=ref,
                            n=m.sum(),
                            rounds=len(np.unique(rid[m])),
                            rate=np.average(y[m], weights=w),
                            forecast=np.average(mixed[m], weights=w),
                            brier=np.average(err[m], weights=w),
                            ref_brier=np.average((v[m] - y[m]) ** 2, weights=w),
                            delta=np.average(diff, weights=w),
                            low=lo,
                            high=hi,
                            trade_brier=np.average((p[m, :10].sum(1) - (target[m] < 10)) ** 2, weights=w),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "worldfirstfit16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=run, with_state=True)
