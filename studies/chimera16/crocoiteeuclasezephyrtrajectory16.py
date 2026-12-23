"""Describe per-player approach, heading, trade support and predicted risk after utility changes."""

import numpy as np
import pandas as pd
from crocoiteeuclasexylemdata16 import G, follow
from crocoiteeuclasezephyrscore16 import OUT, load, marginal, path, store


def main():
    b, z, _, _ = load()
    s = b["s"]
    with np.load(path("data")) as f:
        lag = f["lag"]
        keep = f["32_valid"] & f["16_valid"] & f["ok"]
    with np.load(store("data")) as f:
        valid = f["mask"] & keep[:, None]
        # For each observer, choose the strongest incoming threat at +16 without looking ahead.
        select = f["16_aim"][:, :, 3] + 0.4 * f["16_range"][:, :, 0] + 0.3 * f["16_lead"][:, :, 3]
        best = np.where(valid, select, -np.inf).reshape(len(s), 10, 5).argmax(2)
        row, i = np.where(b["alive"] & keep[:, None])
        col = i * 5 + best[row, i]
        assert valid[row, col].all()
        j = G[col]
        before = f["16_cover"][row, col, 0]
        after = f["32_cover"][row, col, 0]
        expired = f["32_expired"][row, i]
        stay = f["32_persistent"][row, i]
        change = f["32_utility"][row, col]
        y = f["y"]
    start, mid, end = [z["x"][s, n] for n in (4, 6, 8)]
    diff = mid[row, j, :3] - mid[row, i, :3]
    direction = diff / np.linalg.norm(diff, axis=1, keepdims=True).clip(1)
    approach = ((end[row, i, :3] - mid[row, i, :3]) * direction).sum(1)
    earlier = ((mid[row, i, :3] - start[row, i, :3]) * direction).sum(1)

    def aim(x):
        return follow(mid, mid, x[:, :, 3:5])[row, i, j]

    gain = aim(end) - aim(mid)
    pre = aim(mid) - aim(start)
    with np.load(store("net")) as net, np.load(store("early")) as early:
        stale = early["strict_cue_64"]
        now = net["strict_cue_64"]
    actual = y & (lag <= 64)[:, None]
    v, g = marginal(actual)
    oldv, oldg = marginal(stale)
    newv, newg = marginal(now)
    rows = []
    for key, mask in dict(
        all=row >= 0,
        expire=expired,
        stay=stay,
        smoke_open=change[:, 1] > 0,
        smoke_held=change[:, 3] > 0,
        corner=change[:, 5] > 0,
        clear=change[:, 9] > 0,
    ).items():
        for activity, use in dict(
            all=mask,
            advance=mask & (approach > 8),
            retreat=mask & (approach < -8),
            covered=mask & (before > 0.1),
            alone=mask & (before <= 0.1),
        ).items():
            if not use.any():
                continue

            def avg(x, use=use):
                return x[use].mean()

            rows.append(
                dict(
                    group=key,
                    activity=activity,
                    n=use.sum(),
                    rounds=np.unique(z["r"][s[row[use]]]).size,
                    pre=avg(pre),
                    turn=avg(gain),
                    turn_rate=avg(gain > 0.1),
                    prior_travel=avg(earlier),
                    travel=avg(approach),
                    support_before=avg(before),
                    support_after=avg(after),
                    killed=avg(v[row, i]),
                    kill=avg(g[row, i]),
                    oldrisk=avg(oldv[row, i]),
                    risk=avg(newv[row, i]),
                    oldattack=avg(oldg[row, i]),
                    attack=avg(newg[row, i]),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezephyrtrajectory.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
