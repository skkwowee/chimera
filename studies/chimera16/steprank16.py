"""Within-step orientation by team equipment rank at freeze end.

Compare surviving listeners to the same in-radius blocked opponent step
using pulse windows. Average ranks for ties (5 highest among original five).
Each step gets one vote per comparison. Rotations assign another teammate's
freeze gear to each listener before reapplying the same rank gap threshold.
Clipped yaw-error gains over half-seconds use the fixed step bearing. No
receipt, role, causality or round-win claims. Intervals resample series.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    gear = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[:, 0, :, 2].reshape(len(d), 2, 5)
    assert np.isfinite(gear).all()
    diff = gear[:, :, :, None] - gear[:, :, None, :]
    rank = (3 + 0.5 * np.sign(diff).sum(3)).reshape(len(d), 10)
    with np.load(OUT / "pulsefeatures-local.npz") as z:
        x = z["core"]
        r, e = np.where(x[..., 2] > 0)
        i = e // 5
        j = 5 * (1 - i // 5) + e % 5
        pre = z["before"][r, e, 1] * 90
        post = z["actual"][r, e, 1] * 90
        angle = np.degrees(np.arccos(x[r, e, 5].clip(-1, 1)))
        distance = -700 * np.log(x[r, e, 3])
        age = x[r, e, 4] * 128
    step = r * 10 + j
    data = pd.DataFrame(dict(step=step, listener=i))
    ids = data.reset_index().merge(data.reset_index(), on="step")
    ids = ids[ids.listener_x < ids.listener_y]
    a, b = ids.index_x.to_numpy(), ids.index_y.to_numpy()
    assert (age[a] == age[b]).all() and (i[a] // 5 == i[b] // 5).all()
    match = (abs(angle[a] - angle[b]) <= 30) & (abs(distance[a] - distance[b]) <= 300) & (abs(pre[a] - pre[b]) <= 15)
    strict = (abs(angle[a] - angle[b]) <= 15) & (abs(distance[a] - distance[b]) <= 200) & (abs(pre[a] - pre[b]) <= 10)
    series = pd.factorize(d.series.to_numpy())[0][r]
    size = series.max() + 1
    draws = np.random.default_rng(16).multinomial(size, np.ones(size) / size, size=2000)
    rows = []
    for rot in range(5):
        assigned = rank[r, i // 5 * 5 + (i + rot) % 5]
        hi = np.where(assigned[a] > assigned[b], a, b)
        lo = np.where(assigned[a] > assigned[b], b, a)
        gap = assigned[hi] - assigned[lo]
        for split, base in [("pooled", r[a] >= 0), ("scored", r[a] < n), ("extra", r[a] >= n)]:
            for label, keep in [("raw", base), ("matched", base & match), ("strict", base & strict)]:
                m = keep & (gap >= 2)
                h, l = hi[m], lo[m]
                _, g, counts = np.unique(step[h], return_inverse=True, return_counts=True)
                w = 1 / counts[g]

                def avg(v, w=w):
                    return np.average(v, weights=w)

                def interval(v, h=h, l=l, w=w, draws=draws, size=size, series=series):
                    num = draws @ np.bincount(series[h], weights=w * (v[h] - v[l]), minlength=size)
                    den = draws @ np.bincount(series[h], weights=w, minlength=size)
                    return np.quantile(num[den > 0] / den[den > 0], [0.025, 0.975])

                turn = (post > 13.5).astype(float)
                low, high = interval(turn)
                rows.append(
                    dict(
                        rotation=rot,
                        split=split,
                        scope=label,
                        steps=len(counts),
                        pairs=len(h),
                        angle_gap=avg(angle[h] - angle[l]),
                        distance_gap=avg(distance[h] - distance[l]),
                        prior_gap=avg(pre[h] - pre[l]),
                        post_gap=avg(post[h] - post[l]),
                        net_gap=avg((post[h] - pre[h]) - (post[l] - pre[l])),
                        high_away=avg(post[h] < -13.5),
                        low_away=avg(post[l] < -13.5),
                        high_turn=avg(turn[h]),
                        low_turn=avg(turn[l]),
                        turn_diff=avg(turn[h] - turn[l]),
                        lower=low,
                        upper=high,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "steprank.csv", index=False, float_format="%.6f")
    print(df[(df.rotation == 0) | ((df.split == "pooled") & (df.scope == "matched"))].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
