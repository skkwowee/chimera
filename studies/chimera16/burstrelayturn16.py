"""Teammate turns around a shooter's first shot after 32 quiet ticks.

Freeze the helper position at onset and compare yaw toward a point 1000
units along the recorded shot versus +/-30 degree yaw controls at the
same range. Interpolate wrapped 8 Hz yaw. Compare equal pre/post intervals
and a 250 ms earlier placebo. Nearest is chosen before survival censoring.
Condition on response survival, not on shooter survival. Results describe
selected replay events, not demonstrated perception or communication.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def wrap(x):
    return (x + 180) % 360 - 180


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[:n]
    shots = np.load(OUT / "burstpose-local.npy", mmap_mode="r")[:n]
    reply = np.load(OUT / "burstreply-local.npy", mmap_mode="r")[:n]
    r, j = np.where(shots[..., 0] > 0)
    a = shots[r, j]
    tick = 128 - (a[:, 0].astype(int) - 1)
    assert ((tick >= 33) & (tick <= 64)).all()
    pitch = np.deg2rad(a[:, 4, None])
    yaw = np.deg2rad(a[:, 5, None] + [0, -30, 30])
    points = a[:, None, 1:3] + 1000 * np.cos(pitch[..., None]) * np.stack([np.cos(yaw), np.sin(yaw)], 2)
    slots = np.arange(10)
    live = pose[r, tick // 8, :, 5] > 0
    e, k = np.where(live & (j[:, None] // 5 == slots // 5) & (j[:, None] != slots))
    s = r[e]
    t = tick[e]
    q = pose[s, :, k]
    row = np.arange(len(e))

    def sample(offset):
        time = t + offset
        left = time // 8
        right = (time + 7) // 8
        x = q[row, left]
        y = q[row, right]
        fraction = time % 8 / 8
        return (
            x[:, :2] + fraction[:, None] * (y[:, :2] - x[:, :2]),
            x[:, 3] + fraction * wrap(y[:, 3] - x[:, 3]),
            (x[:, 5] > 0) & (y[:, 5] > 0),
        )

    pos, _, valid = sample(0)
    delta = points[e] - pos[:, None]
    angle = np.rad2deg(np.arctan2(delta[..., 1], delta[..., 0]))
    distance = np.linalg.norm(pos - a[e, 1:3], axis=1)
    nearest = distance == pd.Series(distance).groupby(e).transform("min").to_numpy()
    quiet = ~reply[s, j[e], k, 1:3].any(1)

    def error(offset):
        _, facing, alive = sample(offset)
        return abs(wrap(angle - facing[:, None])), alive

    start, _ = error(0)
    rows = []
    for span in (16, 32):
        prev, b = error(-span)
        later, c = error(span)
        before = prev - start
        after = start - later
        good = valid & b & c
        sep = abs(wrap(angle[:, 1:] - angle[:, :1]))
        gap = abs(start[:, 1:] - start[:, :1])
        trend = abs(before[:, 1:] - before[:, :1])
        matched = (sep >= 15) & (gap <= 15) & (trend <= 10)
        control = 1 + np.where(matched, gap + trend, np.inf).argmin(1)
        for label, keep in dict(
            all=good,
            quiet=quiet,
            nearest=nearest,
            near=distance <= 600,
            quiet_nearest=quiet & nearest,
            matched=matched.any(1),
        ).items():

            def ctrl(x, label=label, control=control):
                return x[row, control] if label == "matched" else x[:, 1:].mean(1)

            ok = good & keep
            diff = after[:, 0] - ctrl(after)
            prior = before[:, 0] - ctrl(before)
            change = diff - prior
            data = dict(
                event=e,
                prior=before[:, 0],
                prior_control=ctrl(before),
                post=after[:, 0],
                post_control=ctrl(after),
                prior_gap=prior,
                post_gap=diff,
                net=change,
            )
            if span == 16:
                earlier = error(-32)[0] - prev
                data["placebo"] = prior - (earlier[:, 0] - ctrl(earlier))
            tab = pd.DataFrame(data)[ok].groupby("event").mean()
            ix = r[tab.index]
            by = tab.net.groupby(dev.series.to_numpy()[ix]).agg(["sum", "size"]).to_numpy()
            draws = np.random.default_rng(16).integers(0, len(by), size=(4000, len(by)))
            top, bot = by[draws].sum(1).T
            lo, hi = np.quantile(top / bot, [0.025, 0.975])
            rows.append(
                dict(
                    ms=span * 1000 // 64,
                    scope=label,
                    shots=len(r),
                    events=len(tab),
                    windows=np.unique(ix).size,
                    links=ok.sum(),
                    series=len(by),
                    positive=(by[:, 0] > 0).sum(),
                    **tab.mean().to_dict(),
                    lower=lo,
                    upper=hi,
                    clipped=tab.net.clip(-10, 10).mean(),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "burstrelayturn.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
