"""Does a teammate turn toward a newly visible opponent they cannot see?

First team sight of this opponent within the historical four seconds,
exactly one teammate with potential sight at that sample. Compare a second
enemy unseen by the team through that sample, holding both bearings fixed.
Only the responder must survive through the response. Snapshot estimates
cannot establish the exact onset, attention, hearing or communication.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def wrap(v):
    return (v + 180) % 360 - 180


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    hist = h[:, -9:]
    live = hist[..., 5] > 0
    side = np.arange(10) // 5
    view = np.load(OUT / "pastview-local.npz")["possible"]
    view &= side[:, None] != side
    count = view.sum(2)
    seen = np.maximum.accumulate(count > 0, axis=1)
    onset = seen.argmax(1)
    r, j = np.where((onset >= 2) & (onset <= 6))
    t = onset[r, j]
    sole = count[r, t, j] == 1
    r, t, j = r[sole], t[sole], j[sole]
    observer = view[r, t, :, j].argmax(1)
    g, i = np.where(live[r, t] & (side == side[observer, None]) & (np.arange(10) != observer[:, None]))
    r, t, j, k = r[g], t[g], j[g], observer[g]
    assert not view[r, t, i, j].any()
    idx = np.arange(len(r))
    alt = live[r, t] & ~seen[r, t] & (side == side[j, None])
    delta = hist[r, t, :, :3] - hist[r, t, i, None, :3]
    dist = np.linalg.norm(delta, axis=2).clip(min=1)
    theta = np.rad2deg(np.arctan2(delta[..., 1], delta[..., 0]))

    def err(frame):
        return abs(wrap(theta - hist[r, frame, i, 3, None]))

    start = err(t)
    gap = abs(start - start[idx, j, None])
    ratio = abs(np.log(dist / dist[idx, j, None]))
    sep = abs(wrap(theta - theta[idx, j, None]))
    reciprocal = view[r, t, j, k]
    ser = d.series.to_numpy()[r]
    rows = []
    for horizon in (1, 2):
        before = err(t - horizon) - start
        after = start - err(t + horizon)
        drift = abs(before - before[idx, j, None])
        cost = gap / 15 + drift / 10 + ratio / np.log(2)
        possible = alt & (gap <= 15) & (ratio <= np.log(2)) & (drift <= 10)
        for label, eligible in [("matched", possible), ("separated", possible & (sep >= 20))]:
            b = np.where(eligible, cost, np.inf).argmin(1)
            use = eligible.any(1) & live[r, t + horizon, i]
            hidden = np.ones(len(r), bool)
            for step in range(1, horizon + 1):
                hidden &= ~view[r, t + step, i, j] & ~view[r, t + step, i, b]
            prior = before[idx, j] - before[idx, b]
            post = after[idx, j] - after[idx, b]
            for group, flag in [("scored", r < n), ("extra", r >= n)]:
                for scope, f in dict(
                    all=use,
                    hidden=hidden,
                    oneway=~reciprocal,
                    reciprocal=reciprocal,
                    hidden_oneway=hidden & ~reciprocal,
                    stable=hidden & (live[r, t] == live[r, t + horizon]).all(1),
                ).items():
                    q = use & flag & f
                    if not q.any():
                        continue
                    diff = post[q] - prior[q]
                    by = pd.Series(diff).groupby(ser[q]).agg(["sum", "size"]).to_numpy()
                    draw = np.random.default_rng(16).integers(0, len(by), (3000, len(by)))
                    top, bot = by[draw].sum(1).T
                    lo, hi = np.quantile(top / bot, [0.025, 0.975])
                    rows.append(
                        dict(
                            group=group,
                            match=label,
                            scope=scope,
                            ms=500 * horizon,
                            links=q.sum(),
                            events=np.unique(r[q] * 10 + j[q]).size,
                            windows=np.unique(r[q]).size,
                            series=len(by),
                            prior_gap=prior[q].mean(),
                            actual=after[idx, j][q].mean(),
                            wrong=after[idx, b][q].mean(),
                            post_gap=post[q].mean(),
                            net=diff.mean(),
                            low=lo,
                            high=hi,
                            positive=(by[:, 0] > 0).sum(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "relayturn.csv", index=False)


if __name__ == "__main__":
    main()
