"""First hit timing at fixed replay volumes, development spectator only."""

from functools import partial

import numpy as np
import pandas as pd
from worldammotiming16 import OUT, compare, evaluate, joint, main, test


def assess(d, rid, s, stable, x, g, dst, y, t, block):
    active = y < 10
    assert active.sum() == 789 and ((t[active] >= 1) & (t[active] <= 64)).all()
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    count = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
    rows = []
    calibration = []
    z = np.c_[x, block[g], stable[g]]
    for split, rf in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        fold = rf[rid]
        baseline = joint(z, g, dst, y, series[rid], fold)
        for ticks in (16, 32):
            late = active & (t >= ticks)
            target = np.where(active, y + 10 * late, 20)
            assert (target == 20).sum() == (~active).sum()
            p = joint(z, g, dst, target, series[rid], fold, competing=True)
            only = joint(z, g, dst, np.where(late, y, 10), series[rid], fold)
            for name, q, truth in [
                ("base_null", baseline[:, 10], ~active),
                ("no_unique", p[:, 20], ~active),
                ("early", p[:, :10].sum(1), active & ~late),
                ("timely", p[:, 10:20].sum(1), late),
                ("only", 1 - only[:, 10], late),
            ]:
                buckets = np.digitize(q, [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
                for b in [-1, *np.unique(buckets)]:
                    use = buckets == b if b >= 0 else np.ones(len(y), bool)
                    calibration.append(
                        dict(
                            split=split,
                            ticks=ticks,
                            event=name,
                            bin=b,
                            players=use.sum(),
                            expected=q[use].sum(),
                            observed=truth[use].sum(),
                            brier=((q[use] - truth[use]) ** 2).mean(),
                        )
                    )
            refs = {}
            for name, mass in dict(
                base=baseline[:, :10], merged=p[:, :10] + p[:, 10:20], only=only[:, :10], competing=p[:, 10:20]
            ).items():
                confidence = mass.max(1)
                best = mass.argmax(1)
                rank = np.lexsort((s, -confidence, rid))
                pick = rank[np.r_[True, np.diff(rid[rank]) != 0]]
                np.testing.assert_array_equal(rid[pick], np.arange(len(d)))
                for volume in (0.1, 0.2, 0.3):
                    call = []
                    for f in np.unique(rf):
                        pool = pick[rf == f]
                        call.extend(pool[np.argsort(-confidence[pool], kind="stable")[: round(volume * len(pool))]])
                    call = np.asarray(call)
                    good = call[y[call] == best[call]]
                    score = np.zeros(len(d))
                    score[rid[good]] = late[good]
                    if name == "base":
                        refs[volume] = score
                    diff = score - refs[volume]
                    sums = np.bincount(ids, weights=diff)
                    lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            ticks=ticks,
                            model=name,
                            volume=volume,
                            calls=len(call),
                            expected=confidence[call].sum(),
                            correct=len(good),
                            wrong=len(call) - len(good),
                            short=(~late[good]).sum(),
                            timely=int(score.sum()),
                            half=(t[good] >= 32).sum(),
                            no_unique=(~active[call]).sum(),
                            delta=diff.mean(),
                            low=lo,
                            high=hi,
                        )
                    )
    for key, data in [("scores", rows), ("calibration", calibration)]:
        pd.DataFrame(data).to_csv(OUT / f"worldammowindow16_{key}.csv", index=False, float_format="%.10f")


def run(d, now, *args):
    return compare(
        d,
        now,
        *args,
        extension=partial(evaluate, now=now, with_time=True, extension=partial(test, extension=assess)),
        all_pairs=True,
    )


if __name__ == "__main__":
    main(extension=run)
