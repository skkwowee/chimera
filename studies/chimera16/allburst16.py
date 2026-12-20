"""Development-only repeated firearm injury audit.

Eligibility as in allrank16. Prior hits use every untied opposing gun injury
in the same round in ticks -32..-1, irrespective of helper eligibility.
No filtering on later round duration or reply. A return means strictly
earlier helper damage than incoming damage in ticks 1..32. Identity is
round, return tick, helper, shooter. Multiple first helpers are retained.
Shared counts refer to all eligible injuries, including other groups.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    z = np.load(OUT / "allhit-local.npz")
    d = load_forecasts()[0]
    r, t, i, j = [z[x].astype(int) for x in ("r", "tick", "i", "j")]
    assert ((r >= 0) & (r < len(d)) & (i // 5 != j // 5)).all()
    pos = z["pose"]
    slots = np.arange(10)
    ix = np.arange(len(t))
    live = pos[:, :, :, 5] > 0
    pool = live[:, 0] & (j[:, None] != slots) & (j[:, None] // 5 == slots // 5)
    valid = (live[:, 1] | ~pool).all(1) & live[ix, :, j].all(1) & live[ix, :, i].all(1)
    take = valid & (pool.sum(1) >= 2) & (~pool | z["fresh"]).all(1)
    prior = np.zeros(len(t), int)
    pair = np.zeros(len(t), bool)
    simultaneous = np.zeros(len(t), bool)
    for rows in pd.Series(r).groupby(r).indices.values():
        dt = t[rows, None] - t[rows]
        before = (dt >= 1) & (dt <= 32)
        prior[rows] = before.sum(1)
        pair[rows] = (before & (j[rows, None] == j[rows]) & (i[rows, None] == i[rows])).any(1)
        simultaneous[rows] = (dt == 0).sum(1) > 1
    out = np.where(pool, z["reply"], 33)
    a = out.min(1)
    b = np.where(pool, z["incoming"], 33).min(1)
    wins = a < b
    ev, k = np.where((take & wins)[:, None] & (out == a[:, None]))
    ret = pd.DataFrame(dict(r=r[ev], tick=t[ev] + a[ev], helper=k, shooter=i[ev]))
    key = ret.groupby(list(ret)).ngroup().to_numpy()
    shared = np.bincount(key)[key] > 1
    # Same-tick impacts can be eligible together. One deterministic alert
    # per onset provides a separate check using only the known impact set.
    onset = take & (prior == 0)
    v = np.flatnonzero(onset)
    order = v[np.lexsort((j[v], t[v], r[v]))]
    keep = ~pd.DataFrame(dict(r=r[order], t=t[order])).duplicated().to_numpy()
    unique = np.zeros(len(t), bool)
    unique[order[keep]] = True
    groups = dict(
        all=take,
        quiet=onset,
        one_per_onset=unique,
        repeated=prior > 0,
        same_pair=pair,
        other_pair_only=(prior > 0) & ~pair,
        prior_one=prior == 1,
        prior_multi=prior >= 2,
    )
    rows = []
    for group, mask in groups.items():
        for side, s in dict(both=take, T=j < 5, CT=j >= 5).items():
            use = take & mask & s
            yes = use & wins
            ret_ix = use[ev]
            if not use.any():
                continue
            rows.append(
                dict(
                    group=group,
                    victim_side=side,
                    events=use.sum(),
                    rounds=np.unique(r[use]).size,
                    series=d.series.iloc[r[use]].nunique(),
                    other_same_tick=simultaneous[use].sum(),
                    helper_first=yes.sum(),
                    shooter_first=(b[use] < a[use]).sum(),
                    tied=((b[use] == a[use]) & (a[use] < 33)).sum(),
                    neither=((a[use] == 33) & (b[use] == 33)).sum(),
                    rate=yes.sum() / use.sum(),
                    return_links=ret_ix.sum(),
                    distinct_returns=np.unique(key[ret_ix]).size,
                    shared_returns=np.unique(key[ret_ix & shared]).size,
                    events_sharing_return=np.unique(ev[ret_ix & shared]).size,
                    median_ticks=np.median(a[yes]) if yes.any() else np.nan,
                    ticks1_8=(a[yes] <= 8).sum(),
                    ticks9_16=((a[yes] > 8) & (a[yes] <= 16)).sum(),
                    ticks17_32=(a[yes] > 16).sum(),
                    ended_before32=(z["remaining"][use] < 32).sum(),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "allburst.csv", index=False)
    print(table.iloc[:12].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
