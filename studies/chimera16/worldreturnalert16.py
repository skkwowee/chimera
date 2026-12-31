"""First fixed-threshold trade call per eligible development round. Spectators only."""

import numpy as np
import pandas as pd
from worldreturncal16 import OUT, calibrate, joint, main, top


def study(d, u, i, k, now, own, other, peer, designs, y, delay):
    z = designs["paths"]
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    rnd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    tick = d.kill_tick.to_numpy()
    order = np.lexsort((tick, rnd))
    assert not ((np.diff(rnd[order]) == 0) & (np.diff(tick[order]) <= 0)).any()
    rounds, first = np.unique(rnd[order], return_index=True)
    count = np.bincount(ids[order[first]])
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))

    def interval(c):
        sums = np.bincount(ids[c], minlength=len(count))
        return np.quantile(100 * sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])

    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        for lead in (0, 32):
            truth = np.where(delay >= lead, y, 10)
            p = joint(z, u, i, truth, series, fold)
            pick, raw = top(p)
            beta = calibrate(z, u, i, truth, series, fold, ids, p)[:, 1]
            for method, conf in [("raw", raw), ("beta", beta)]:
                for threshold in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                    eligible = order[conf[order] >= threshold]
                    c = eligible[np.unique(rnd[eligible], return_index=True)[1]]
                    assert len(c) == len(np.unique(rnd[c]))
                    assert (
                        np.array_equal(
                            tick[c],
                            np.minimum.reduceat(
                                tick[eligible], np.flatnonzero(np.r_[True, np.diff(rnd[eligible]) != 0])
                            ),
                        )
                        if len(c)
                        else True
                    )
                    good = pick[c] == y[c]
                    timely = good & (delay[c] >= 32)
                    low, high = interval(c[~good])
                    lo, hi = interval(c[timely])
                    rows.append(
                        dict(
                            split=split,
                            lead=lead,
                            method=method,
                            threshold=threshold,
                            rounds=len(rounds),
                            calls=len(c),
                            expected=conf[c].sum(),
                            target_correct=(pick[c] == truth[c]).sum(),
                            correct=good.sum(),
                            quarter=(good & (delay[c] >= 16)).sum(),
                            half=timely.sum(),
                            second=(good & (delay[c] >= 64)).sum(),
                            wrong=(~good & (y[c] < 10)).sum(),
                            none=(y[c] == 10).sum(),
                            coverage=len(c) / len(rounds),
                            false100=100 * (~good).sum() / len(rounds),
                            false_low=low,
                            false_high=high,
                            late100=100 * (good & ~timely).sum() / len(rounds),
                            useful100=100 * timely.sum() / len(rounds),
                            useful_low=lo,
                            useful_high=hi,
                        )
                    )
            print(split, lead, len(rounds), beta.max(), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "worldreturnalert16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=study)
