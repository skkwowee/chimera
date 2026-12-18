"""Development-only future damage race after asymmetric potential visibility.

One observation per cutoff and ordered E,A pair. E potentially sees A, A
cannot potentially see E, and >=1 live teammate B of A potentially sees E.
Visibility estimates are not perception. Earliest B->E across all such B
competes with E->A; other hits do not end this race. Multiple observations
can share a window, damage event or round. All damage timestamps are
FUTURE LABELS only, strictly 1..128 ticks after cutoff, no predictors fit.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    live = h[:, -1, :, 5] > 0
    with np.load(OUT / "pastview-local.npz") as f:
        possible = f["possible"]
    v = possible[:, -1]
    slots = np.arange(10)
    rivals = slots[:, None] // 5 != slots // 5
    r, e, a = np.where(v & ~v.transpose(0, 2, 1) & rivals & live[:, :, None] & live[:, None, :])
    allies = live[r] & (slots // 5 == a[:, None] // 5) & (slots != a[:, None])
    helper = allies & v[r, :, e]
    keep = helper.any(1)
    r, e, a, allies, helper = [x[keep] for x in (r, e, a, allies, helper)]
    assert v[r, e, a].all() and not v[r, a, e].any()
    one = helper.sum(1) == 1
    b = helper.argmax(1)
    other = allies & ~helper

    def yaw(i, j):
        x = h[r, -1, i]
        delta = h[r, -1, j, :2] - x[:, :2]
        bearing = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
        return abs((bearing - x[:, 3] + 180) % 360 - 180)

    better = yaw(b, e) < yaw(e, a)
    groups = {
        "all": r >= 0,
        "scored": r < n,
        "extra": r >= n,
        "single": one,
        "multiple": ~one,
        "single_helper_closer_yaw": one & better,
        "single_enemy_closer_or_equal_yaw": one & ~better,
        "single_enemy_sees_helper": one & v[r, e, b],
        "single_enemy_blind_to_helper": one & ~v[r, e, b],
        "single_new_helper_sight": one & ~possible[r, -2, b, e],
        "single_existing_helper_sight": one & possible[r, -2, b, e],
        "single_with_other_ally": one & other.any(1),
    }
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    # FUTURE LABELS: never select observations or groups based on these times.
    labels = np.load(OUT / "hurttype-local.npy", mmap_mode="r")
    assert len(labels) == len(d)
    rows = []
    for kind in ["gun", "any"]:

        def first(t, kind=kind):
            lag = t[..., 0:1] if kind == "gun" else t
            return np.where((lag > 0) & (lag <= 128), lag, 129).min(-1)

        enemy = first(labels[r, e, a])
        incoming = first(labels[r, :, e])
        cover = np.where(helper, incoming, 129).min(1)
        alt = ((incoming < enemy[:, None]) & other).sum(1) / other.sum(1).clip(min=1)
        for name, g in groups.items():
            if not g.any():
                continue
            x, y = enemy[g], cover[g]
            ef = (x < y).sum()
            bf = (y < x).sum()
            tied = ((x == y) & (x <= 128)).sum()
            none = ((x == 129) & (y == 129)).sum()
            assert ef + bf + tied + none == len(x)
            rows.append(
                dict(
                    damage=kind,
                    group=name,
                    pairs=len(x),
                    windows=np.unique(r[g]).size,
                    rounds=np.unique(rounds[g]).size,
                    enemy_first=ef,
                    helper_first=bf,
                    tie=tied,
                    neither=none,
                    both=((x <= 128) & (y <= 128)).sum(),
                    enemy_first_rate=ef / len(x),
                    helper_first_rate=bf / len(x),
                    uniform_unsighted_ally_first_rate=alt[g].mean() if name == "single_with_other_ally" else np.nan,
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "blindrace.csv", index=False, float_format="%.6f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
