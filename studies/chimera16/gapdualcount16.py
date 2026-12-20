"""Outcome ceilings on fixed development spectator calls, no refitting.
A pair is an unordered T/CT combination with firearm HP damage during
ticks +1..192. Reciprocal requires recorded damage both ways during this
window, regardless of order. Timing compares first damage per pair only.
Distinct-pair coverage is separate from any-hit precision. Oracle counts
are descriptive maxima given realized outcomes. No future inputs to scores.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    rows = []
    for split in ["teams", "maps"]:
        z = np.load(OUT / f"gaplatent-{split}-local.npz")
        r = z["r"]
        np.testing.assert_array_equal(r, np.load(OUT / f"gapname-{split}-local.npz")["r"])
        gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        damage = np.where((gun > 0) & (gun <= 192), gun, 193)
        x = damage[:, :5, 5:].reshape(len(r), 25)
        y = damage[:, 5:, :5].transpose(0, 2, 1).reshape(len(r), 25)
        times = np.minimum(x, y)
        reciprocal = np.maximum(x, y) <= 192
        n = (times <= 192).sum(1)
        any_hit = n > 0
        multi = n > 1
        order = np.argsort(times, axis=1, kind="stable")
        first, second = np.take_along_axis(times, order[:, :2], axis=1).T
        gap = second - first
        first_ties = (times == first[:, None]).sum(1)
        shared = (order[:, 0] // 5 == order[:, 1] // 5) | (order[:, 0] % 5 == order[:, 1] % 5)
        unambiguous = (first_ties == 1) & ((times == second[:, None]).sum(1) == 1) & multi
        f = np.load(OUT / "nextfire-local.npy")[r]
        shot = np.where(f > 0, f, 193).min(1)
        assert (shot[any_hit] <= first[any_hit]).all()
        p = z["mixed"]
        pair = (p[:, :5, 5:] + p[:, 5:, :5].transpose(0, 2, 1)).reshape(len(r), 25)
        pick = pair.argmax(1)
        a = np.arange(len(r))
        result = times[a, pick]
        for scope, m in dict(
            all=a >= 0,
            half_second=shot >= 32,
            one_second=shot >= 64,
            early=shot < 32,
            single=n == 1,
            multiple=multi,
            two=n == 2,
            three_plus=n >= 3,
            score30=pair.max(1) >= 0.3,
            score50=pair.max(1) >= 0.5,
            score70=pair.max(1) >= 0.7,
        ).items():
            active = m & any_hit
            more = m & multi
            correct = m & (result <= 192)
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    calls=m.sum(),
                    series=d.series.iloc[r[m]].nunique(),
                    zero=(m & ~any_hit).sum(),
                    single=(m & (n == 1)).sum(),
                    multiple=more.sum(),
                    three_plus=(m & (n >= 3)).sum(),
                    pairs=n[m].sum(),
                    one_way=n[m].sum() - reciprocal[m].sum(),
                    reciprocal=reciprocal[m].sum(),
                    reciprocal_same_tick=(reciprocal[m] & (x[m] == y[m])).sum(),
                    any_ceiling=active.sum(),
                    reciprocal_ceiling=reciprocal[m].any(1).sum(),
                    unique_first=(active & (first_ties == 1)).sum(),
                    tied_first=(more & (gap == 0)).sum(),
                    within_8=(more & (gap <= 8)).sum(),
                    within_32=(more & (gap <= 32)).sum(),
                    first_two_unique=(m & unambiguous).sum(),
                    shared_player=(m & unambiguous & shared).sum(),
                    median_gap_s=np.median(gap[more]) / 64 if more.any() else np.nan,
                    oracle_precision=active.sum() / m.sum(),
                    oracle_pair_recall=active.sum() / n[m].sum(),
                    mixed_hits=correct.sum(),
                    mixed_first=(correct & (result == first)).sum(),
                    mixed_later=(correct & (result > first)).sum(),
                    mixed_reciprocal=reciprocal[a, pick][m].sum(),
                )
            )
    out = pd.DataFrame(rows)
    assert (out.single + out.multiple == out.any_ceiling).all()
    out.to_csv(OUT / "gapdualcount.csv", index=False)
    print(out.query("scope in ['all','multiple','half_second','one_second']").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
