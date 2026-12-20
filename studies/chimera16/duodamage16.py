"""Scored development descriptions of paired gunfire and shared targets.

Require no firearm discharge by anyone on the side in ages 0..31, and at
least two living players. Each named shooter must first fire in +32..192.
All pairs count multiple times if more than two follow. Earliest selects
the first two distinct shooters on the side, slot breaking ties; excludes
sides with any earlier shot. Damage includes every opposing firearm HP hit
through +192 or round end. Per-edge first times identify shared targets but
not repeated hits. These future-defined groups are labels, not predictors.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    live = development()[1][:n, -1, :, 5] > 0
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:n, -1]
    quiet = ~fire.reshape(n, 2, 5).any(2)
    eligible = quiet & (live.reshape(n, 2, 5).sum(2) >= 2)
    lag = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[:n]
    stop = round_limits(dev)
    assert ((lag >= 0) & (lag <= 192) & (lag <= stop[:, None])).all() and not lag[~live].any()
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[:n, :, :, 0]
    first = np.where((gun > 0) & (gun <= 192), gun, 0)
    np.testing.assert_array_equal(first, np.load(OUT / "hurttype-local.npy", mmap_mode="r")[:n, :, :, 0])
    team_lag = np.where(lag > 0, lag, 193).reshape(n, 2, 5)
    order = np.argsort(team_lag, axis=2, kind="stable")
    i, j = np.triu_indices(5, 1)
    r, s, k = np.where(
        eligible[:, :, None]
        & (team_lag[:, :, i] >= 32)
        & (team_lag[:, :, j] >= 32)
        & (team_lag[:, :, i] <= 192)
        & (team_lag[:, :, j] <= 192)
    )
    a, b = 5 * s + i[k], 5 * s + j[k]
    swap = lag[r, a] > lag[r, b]
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    t, u = lag[r, a], lag[r, b]
    gap = u - t
    x, y = first[r, a], first[r, b]
    one = x > 0
    two = y > 0
    shared = (one & two).any(1)
    hit1 = one.any(1)
    hit2 = two.any(1)
    both = hit1 & hit2
    first_shared = np.where(one & two, np.maximum(x, y), 193).min(1)
    matched_first = ((x == np.where(one, x, 193).min(1)[:, None]) & (y == np.where(two, y, 193).min(1)[:, None])).any(1)
    assert not (matched_first & ~shared).any()
    discord = ((one & (x < t[:, None])) | (two & (y < u[:, None]))).any(1)
    earliest = (a % 5 == order[r, s, 0]) & (b % 5 == order[r, s, 1])
    exact = earliest & (team_lag[r, s].max(1) == 193) & ((team_lag[r, s] <= 192).sum(1) == 2)
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []
    for policy, p in dict(all_pairs=t > 0, earliest=earliest, exactly_two=exact).items():
        for name, g in dict(
            all=t > 0,
            tie=gap == 0,
            within16=gap <= 16,
            within32=gap <= 32,
            ticks17_32=(gap > 16) & (gap <= 32),
            ticks33_64=(gap > 32) & (gap <= 64),
            after64=gap > 64,
            both_by128=u <= 128,
            ct=s == 1,
            t_side=s == 0,
        ).items():
            m = p & g
            if not m.any():
                continue
            h = m & shared
            rows.append(
                dict(
                    policy=policy,
                    group=name,
                    eligible_side_windows=eligible.sum(),
                    pairs=m.sum(),
                    side_windows=np.unique(2 * r[m] + s[m]).size,
                    rounds=np.unique(rd[r[m]]).size,
                    short_round=(stop[r[m]] < 192).sum(),
                    median_first_tick=np.median(t[m]),
                    median_gap=np.median(gap[m]),
                    any_hit=(hit1 | hit2)[m].sum(),
                    neither=(~hit1 & ~hit2)[m].sum(),
                    first_only=(hit1 & ~hit2)[m].sum(),
                    second_only=(hit2 & ~hit1)[m].sum(),
                    both=both[m].sum(),
                    same=shared[m].sum(),
                    same_rate=shared[m].mean(),
                    same_given_both=shared[m & both].mean() if (m & both).any() else np.nan,
                    first_targets_overlap=matched_first[m].sum(),
                    damage_before_fire=discord[m].sum(),
                    median_shared_tick=np.median(first_shared[h]) if h.any() else np.nan,
                    median_after_second=np.median(first_shared[h] - u[h]) if h.any() else np.nan,
                )
            )
    out = pd.DataFrame(rows)
    assert (out.neither + out.any_hit == out.pairs).all() and (
        out.first_only + out.second_only + out.both == out.any_hit
    ).all()
    out.to_csv(OUT / "duodamage.csv", index=False)
    print(out.query("group=='all' or policy=='earliest'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
