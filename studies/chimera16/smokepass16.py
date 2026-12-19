"""A loses potential sight of E. Does B hit E first after the forecast?

Strict smoke means an estimated smoke crossing alone breaks A's view at
loss. Ordinary loss has no crossing. Retention requires B sight at every
sample from just before loss to cutoff. Also show newly acquired or absent
B sight. Choose one eligible B per A,E and status by smallest current yaw
error. The wider historical lookback requires A, B and E alive at cutoff.
Only labels use future damage. This is not evidence of a deliberate handoff.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    cache = np.load(OUT / "pastview-local.npz")
    v = cache["possible"]
    smoke = cache["smoke"]
    los = np.load(OUT / "sightpast-local.npy", mmap_mode="r").any(-1)
    clear = los & cache["view"] & (cache["flash"][..., None] <= 0)
    np.testing.assert_array_equal(v, clear & ~smoke)
    side = np.arange(10) // 5
    x = h[:, -1]
    alive = x[:, :, 5] > 0
    last = np.where(v[:, :8], np.arange(8)[None, :, None, None], -1).max(1)
    r, a, e = np.where((last >= 0) & ~v[:, 8] & alive[:, :, None] & alive[:, None, :] & (side[:, None] != side))
    t = last[r, a, e] + 1
    crossing = smoke[r, t, a, e]
    strict = crossing & clear[r, t, a, e]
    ally = (side == side[a, None]) & (np.arange(10) != a[:, None]) & alive[r]
    view = v[r, :, :, e]
    retained = ((np.arange(9)[None, :, None] < t[:, None, None] - 1) | view).all(1)
    assert not (retained & ~view[:, -1]).any()
    delta = x[r, e, None, :2] - x[r, :, :2]
    angle = abs((np.rad2deg(np.arctan2(delta[:, :, 1], delta[:, :, 0])) - x[r, :, 3] + 180) % 360 - 180)
    damage = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[..., 0]
    rows = []
    for status, possible in dict(
        retained=retained, acquired=view[:, -1] & ~retained, absent=~view[:, -1], any_view=view[:, -1]
    ).items():
        eligible = ally & possible
        b = np.where(eligible, angle, np.inf).argmin(1)
        forward = damage[r, b, e]
        reverse = damage[r, e, b]
        for group, g in [("scored", r < n), ("extra", r >= n), ("pooled", r >= 0)]:
            for history, hist in [("last_half", t == 8), ("any", t > 0)]:
                for cause, mask in dict(
                    smoke_only=strict, any_crossing=crossing, ordinary=~crossing, wall=~crossing & ~los[r, t, a, e]
                ).items():
                    q = g & hist & mask & eligible.any(1)
                    for horizon in (64, 128):
                        left = np.where((forward > 0) & (forward <= horizon), forward, 999)
                        right = np.where((reverse > 0) & (reverse <= horizon), reverse, 999)
                        yes = q & (left < right)
                        pair = q & (np.minimum(left, right) < 999)
                        size = q.sum()
                        rows.append(
                            dict(
                                group=group,
                                history=history,
                                cause=cause,
                                status=status,
                                seconds=horizon // 64,
                                links=size,
                                windows=np.unique(r[q]).size,
                                series=d.iloc[r[q]].series.nunique(),
                                b_hit=(q & (left < 999)).sum(),
                                e_hit=(q & (right < 999)).sum(),
                                b_first=yes.sum(),
                                e_first=(q & (right < left)).sum(),
                                tie=(pair & (left == right)).sum(),
                                neither=(q & ~pair).sum(),
                                precision=yes.sum() / size if size else np.nan,
                                median_seconds=np.median(left[yes]) / 64 if yes.any() else np.nan,
                                lead_250ms=(yes & (left >= 16)).sum(),
                                lead_500ms=(yes & (left >= 32)).sum(),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "smokepass.csv", index=False)


if __name__ == "__main__":
    main()
