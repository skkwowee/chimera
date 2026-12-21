"""Audit the time left to reply and the observed association with winning.

These are retrospective strata of the five-second forecast target,
never used as features. Restrict the fixed one-second comparison to
first kills with at least 64 ticks left in the window. Exclude ambiguous
first/second order and ties for second. Keep early round endings.
State-only odds are from strict held forecasts at the original pause.
Raw win differences reflect selection and unmeasured information.
"""

import numpy as np
import pandas as pd
from firstrike16 import I, J
from history16 import OUT, development
from leanwarn16 import bounds
from triggergrid16 import bins
from volleygrid16 import read


def main():
    d, h, _, _ = development()
    t = read()
    r = t["r"]
    with np.load(OUT / "reticlevalue-strict-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        baseline = f["state"]
    a, b = t["k"], t["l"]
    ok = (a >= 0) & ~t["alt"] & ~t["last"]
    team = I[a] < 5
    won = d.win.to_numpy()[r] == team
    p = np.where(team, baseline, 1 - baseline)
    twice = b >= 0
    direct = twice & (J[b] == I[a])
    repeat = twice & (I[b] == I[a])
    run = twice & (I[b] // 5 == I[a] // 5)
    assert not (direct & run).any()
    labels = dict(single=~twice, repeat=repeat, ally=run & ~repeat, trade=direct, other=twice & ~direct & ~run)
    np.testing.assert_array_equal(sum(labels.values()), 1)
    group = d.series.to_numpy()[r]
    size = (h[r, -1, :, 5] > 0).reshape(len(r), 2, 5).sum(2)
    same = size[:, 0] == size[:, 1]
    rows = []
    for key, select in dict(all=ok, T=team, CT=~team, tied=same, five=(size.min(1) == 5)).items():
        for pattern, mask in {"all": ok, **labels}.items():
            ids = ok & select & mask
            lo, hi = bounds(won[ids], group[ids])
            rows.append(
                dict(
                    scope=key,
                    task="observed",
                    role=pattern,
                    n=ids.sum(),
                    rate=ids.sum() / (ok & select).sum(),
                    first_win=won[ids].mean(),
                    low=lo,
                    high=hi,
                    prior=p[ids].mean(),
                    residual=(won[ids] - p[ids]).mean(),
                )
            )
    elapsed = t["time"] - t["lead"]
    idx = bins(t)
    for k, key in enumerate(["1-31", "32-63", "64-159", "160-320", "all"]):
        for horizon, eligible, event in [
            ("remaining", ok, twice),
            ("one_second", t["lead"] <= 256, twice & (elapsed <= 64)),
        ]:
            ids = ok & eligible & ((idx == k) | (k == 4))
            for role, mask in {"any": twice, "trade": direct, "repeat": repeat, "same_side": run}.items():
                y = (event & mask)[ids]
                lo, hi = bounds(y, group[ids])
                rows.append(dict(scope=key, task=horizon, role=role, n=ids.sum(), rate=y.mean(), low=lo, high=hi))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "replywindow.csv", index=False)
    print(
        df.query("(task=='observed' and scope=='tied') or (task!='observed' and role=='any')")
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
