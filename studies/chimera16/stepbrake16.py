"""Tick-aligned motion and firearm activity around opposing step onsets.

The 1100-unit reference is a distance split only. No hearing receipts,
individual radii or sight traces are in this cache. A quiet subset excludes
concurrent events and HP changes, so is retrospective, not causal.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    dev = load_forecasts()[0]
    rows = []
    event = 0
    for (series, demo), _ in dev.groupby(["series", "demo"]):
        cache = np.load(OUT / "tapclock_v2_local" / f"{series}_{demo}.npz")
        for k, s, end in cache["spans"]:
            x = cache[f"x{k}"]
            assert len(x) == end - s + 1
            e = cache[f"e{k}"]
            speed = np.linalg.norm(np.diff(x[:, :, 2:4], axis=0), axis=2) * 64
            steps = e[:, :, 6]
            count = np.vstack([np.zeros(10), np.cumsum(steps, axis=0)])
            onset = steps.copy()
            onset[:64] = False
            onset[-32:] = False
            t, j = np.where(onset)
            for u, a in zip(t, j, strict=True):
                if count[u, a] != count[u - 64, a] or x[u, a, 0] <= 0:
                    continue
                event += 1
                segment = e[u - 31 : u + 33]
                for b in range(5 * (1 - a // 5), 5 * (1 - a // 5) + 5):
                    if speed[u - 64 : u + 32, b].max() > 500 or not (x[u - 64 : u + 33, b, 0] > 0).all():
                        continue
                    if x[u + 32, b, 0] <= 0 or x[u - 64, b, 0] <= 0:
                        continue
                    dist = np.linalg.norm(x[u, a, 2:5] - x[u, b, 2:5])
                    if dist > 1600:
                        continue
                    pre = speed[u - 32 : u, b].mean()
                    early = speed[u - 64 : u - 32, b].mean()
                    post = speed[u : u + 32, b].mean()
                    shots = segment[:, b, 4]
                    other = segment[:, a, :6].any() or segment[:, b, :6].any()
                    quiet = (
                        not other
                        and not x[u - 32 : u + 33, b, 1].any()
                        and (x[u - 32, [a, b], 0] == x[u + 32, [a, b], 0]).all()
                    )
                    strict = quiet and not segment[:, :, :6].any()
                    rows.append(
                        dict(
                            event=event,
                            series=series,
                            distance=dist,
                            pre=pre,
                            early=early,
                            post=post,
                            quiet=quiet,
                            strict=strict,
                            fire_pre=shots[:32].any(),
                            fire_post=shots[32:].any(),
                            moving=pre >= 100,
                            stop=post < 40,
                            listener=b,
                        )
                    )
    raw = pd.DataFrame(rows)
    report = []
    for name, mask in [
        ("all", raw.pre >= 0),
        ("quiet", raw.quiet),
        ("strict", raw.strict),
        ("moving", raw.moving),
        ("moving_quiet", raw.moving & raw.quiet),
    ]:
        frame = raw[mask]
        for tag, lo, hi in [("close", 0, 600), ("inside", 600, 1100), ("outside", 1100, 1600)]:
            g = frame[(frame.distance > lo) & (frame.distance <= hi)]
            report.append(
                dict(
                    group=name,
                    zone=tag,
                    pairs=len(g),
                    events=g.event.nunique(),
                    series=g.series.nunique(),
                    early=g.early.mean(),
                    pre=g.pre.mean(),
                    post=g.post.mean(),
                    change=(g.post - g.pre).mean(),
                    stop=g.stop.mean(),
                    fire_before=g.fire_pre.sum(),
                    fire_after=g.fire_post.sum(),
                    ceased=(g.fire_pre & ~g.fire_post).sum(),
                )
            )
        # Compare listeners on the same step event with similar previous speeds.
        inner = frame[(frame.distance > 600) & (frame.distance <= 1100)]
        outer = frame[frame.distance > 1100]
        m = inner.merge(outer, on="event", suffixes=("_in", "_out"))
        m = m[(abs(m.pre_in - m.pre_out) <= 40) & (abs(m.early_in - m.early_out) <= 60)]
        if m.empty:
            continue
        p = m.pre_in - m.pre_out
        q = m.post_in - m.post_out
        z = m.early_in - m.early_out
        by = (q - p).groupby(m.series_in).mean()
        report.append(
            dict(
                group=name,
                zone="paired_difference",
                pairs=len(m),
                events=m.event.nunique(),
                series=len(by),
                early=z.mean(),
                pre=p.mean(),
                post=q.mean(),
                change=(q - p).mean(),
                stop=m.stop_in.mean() - m.stop_out.mean(),
                slower_series=(by < 0).sum(),
            )
        )
    out = pd.DataFrame(report)
    out.to_csv(OUT / "stepbrake.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
