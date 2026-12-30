"""Compare replay viewpoints at frozen victim alert times. Development only."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaywin16 import deaths
from worldroundalert16 import OUT, collect, first, forecast, main, run


def compare(*args):
    data = run(*args, offset=8, audit=collect)
    d, u, v, _, _, truth, *_ = data
    time = data[-1] - 8
    n = len(d)
    assert n == 820 and (time > 0).all()
    ix = np.arange(n)
    stamp = d.forecast_tick.to_numpy()
    delay = stamp - d.trigger_tick.to_numpy() - 8
    victim, source = deaths(d, delay + data[-1], delay)
    np.testing.assert_array_equal(victim, truth)
    live = np.zeros((n, 10), bool)
    live[u, v] = True
    ok = (victim < 10) & (source >= 0) & (source < 10) & (victim // 5 != source // 5) & live[ix, source.clip(0, 9)]
    k = np.where(ok, source, 10)
    target = np.where(ok, victim, 10)
    assert live[ix[ok], target[ok]].all()
    ids = np.unique(d.series, return_inverse=True)[1]
    rid = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rounds, initial = np.unique(rid, return_index=True)
    count = np.bincount(ids[initial])
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
    folder = Path(__file__).with_name("development")
    thresholds = pd.read_csv(folder / "worldroundalert16_thresholds.csv").query("model=='raw'")
    previous = pd.read_csv(folder / "worldroundalert16_scores.csv").query("model=='raw'")
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:

        def pred(y, fold=fold):
            return forecast((*data[:5], y, *data[6:]), ix, np.ones(n, bool), fold)

        raw = pred(truth)
        a = pred(k)
        b = pred(target)
        early = pred(np.where(time >= 16, k, 10)) + pred(np.where(time >= 16, target, 10))
        scores = dict(raw=raw, killer=a, victim=b, either=a + b, timely=early)
        for budget, group in thresholds[thresholds.split == split].groupby("budget"):
            call = np.zeros(n, bool)
            assert set(group.fold) == set(fold)
            for row in group.itertuples():
                test = fold == row.fold
                pick = first(raw[test].max(1), row.threshold, rid[test], stamp[test])
                call[ix[test][pick]] = True
            ref = previous[(previous.split == split) & (previous.budget == budget)].iloc[0]
            original = call & (raw.argmax(1) == truth)
            assert call.sum() == ref.calls == len(np.unique(rid[call]))
            assert original.sum() == ref.correct and (original & (time >= 16)).sum() == ref.quarter
            for name, p in scores.items():
                who = p.argmax(1)
                assert live[ix, who].all()
                good = call & ((who == k) | (who == target))
                timely = good & (time >= 16)
                if name == "raw":
                    base = timely
                sums = np.bincount(ids, weights=timely.astype(float) - base)
                lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        budget=budget,
                        model=name,
                        rounds=len(rounds),
                        pairs=ok.sum(),
                        calls=call.sum(),
                        eligible=(call & ok).sum(),
                        killer=(call & (who == k)).sum(),
                        victim=(call & (who == target)).sum(),
                        correct=good.sum(),
                        false=(call & ~good).sum(),
                        quarter=timely.sum(),
                        half=(good & (time >= 32)).sum(),
                        changed=(call & (who != raw.argmax(1))).sum(),
                        delta=sums.sum() / len(rounds),
                        low=lo,
                        high=hi,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "worldreplaypick16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=compare, with_state=True)
