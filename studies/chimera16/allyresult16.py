"""Descriptive victim-side wins after sampled injuries with living helpers.
Match each exposed injury to all comparison injuries in other rounds within
the same pre-impact stratum, with replacement. Equal exposed injury weight.
Strictly prior pose 1..8 ticks, plant state 1..32 ticks, HP before the hit.
Race is an observed +1..32 tick grouping, not a predictor. Exclude tied
races. No control for impact severity, equipment, or unobserved tactics.
First means earliest sampled injury with candidates. No causal inference.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from impacthelper16 import candidates


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, idx, k, _, hit, lag, _ = candidates(d, h)
    cache = np.load(OUT / "retaliate-local.npz")
    incoming = cache["race"][r[idx], j[idx], k, 1]
    events, start = np.unique(idx, return_index=True)
    keep = r[events] < n
    a = np.minimum.reduceat(np.where(hit, lag, 33), start)[keep]
    b = np.minimum.reduceat(np.where(incoming > 0, incoming, 33), start)[keep]
    r, j = r[events[keep]], j[events[keep]]
    age, _, prev = cache["event"][r, j, :3].T
    assert len(r) == 1549
    race = dict(helper=a < b, incoming=b < a, neither=(a == 33) & (b == 33))
    y = d.win.to_numpy()[r] == (j < 5)
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, 15 - age // 8]
    col = np.arange(len(r))
    side = j // 5
    alive = (pose[:, :, 5] > 0).reshape(-1, 2, 5).sum(2)
    phase = h[r, 15 - age // 32, 0, 13]
    assert np.isin(phase, [0, 1]).all()
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    ser = d.series.to_numpy()[r]
    tick = d.seconds.to_numpy()[r] * 64 - age
    order = np.lexsort((j, tick, rd))
    first = np.isin(col, order[np.unique(rd[order], return_index=True)[1]])
    rows = []
    for level, hp in dict(bands=np.digitize(prev, [50, 100]), exact=prev).items():
        key = np.unique(np.c_[side, phase, alive, hp], axis=0, return_inverse=True)[1].ravel()
        for scope, m in dict(all=r >= 0, first=first).items():
            for label, ctrl in [("helper", "incoming"), ("helper", "neither"), ("incoming", "neither")]:
                i = np.flatnonzero(m & race[label])
                q = np.flatnonzero(m & race[ctrl])
                matches = (key[i, None] == key[q]) & (rd[i, None] != rd[q])

                def contrast(allow, matches=matches, q=q, i=i):
                    block = matches & allow[q]
                    ok = block.any(1) & allow[i]
                    treated = i[ok]
                    z = block[ok]
                    if not len(treated):
                        return [0, 0, 0, np.nan, np.nan, np.nan]
                    weights = (z / z.sum(1, keepdims=True)).mean(0)
                    left = y[treated].mean()
                    right = weights @ y[q]
                    return [len(treated), np.unique(rd[treated]).size, (weights > 0).sum(), left, right, left - right]

                count, rounds, controls, rate, ref, diff = contrast(m)
                drops = [contrast(m & (ser != s))[-1] for s in np.unique(ser)]
                rows.append(
                    dict(
                        scope=scope,
                        hp=level,
                        race=label,
                        control=ctrl,
                        n=len(i),
                        wins=y[i].sum(),
                        base_n=len(q),
                        base_wins=y[q].sum(),
                        raw=y[i].mean() - y[q].mean(),
                        matched=count,
                        rounds=rounds,
                        controls=controls,
                        rate=rate,
                        reference=ref,
                        diff=diff,
                        omit_series_low=np.nanmin(drops),
                        omit_series_high=np.nanmax(drops),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "allyresult.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
