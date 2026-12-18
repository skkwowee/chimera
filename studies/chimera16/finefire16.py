"""Speed around the last recorded firearm shot in each two-second history.

Use exact 64 Hz shot age to find the 125ms displacement interval ending
at or just after the shot. Keep three intervals on either side, no padded
or dead samples. Single shot means exactly one discharge in the archive.
Repeated shots need not be a continuous burst.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    x = np.load(OUT / "finepose-local.npy", mmap_mode="r")[:n]
    gun = np.load(OUT / "fireclock-local.npz")
    age = gun["age"][:n]
    counts = gun["counts"][:n]
    total = counts.sum(1)
    # End of interval in sample indices, with exact-boundary shots
    # assigned to the interval just completed, as in fireclock.
    end = 16 - age // 8
    r, j = np.where((age >= 0) & (end >= 4) & (end <= 13))
    tick = age[r, j]
    b = end[r, j]
    seq = b[:, None] + np.arange(-4, 4)
    q = x[r[:, None], seq, j[:, None]]
    speed = np.linalg.norm(np.diff(q[:, :, :2], axis=1), axis=2) * 8
    good = (q[..., 5] > 0).all(1) & (speed.max(1) < 500)
    safe = good & (q[:, 0, 5] == q[:, -1, 5])
    many = total[r, j]
    burst = counts[r, 3 - tick // 32, j] >= 3
    series = dev.series.to_numpy()[r]
    # Time placebo: the identical shot-aligned clock applied to the nearest
    # same-team non-shooter alive throughout the comparison interval.
    eligible = (total[r] == 0) & (np.arange(10) // 5 == j[:, None] // 5) & (x[r[:, None], seq, :, 5] > 0).all(1)
    gap = np.linalg.norm(x[r, b, :, :3] - x[r, b, j, None, :3], axis=2)
    peer = np.where(eligible, gap, np.inf).argmin(1)
    other = x[r[:, None], seq, peer[:, None], :2]
    quiet_speed = np.linalg.norm(np.diff(other, axis=1), axis=2) * 8
    matched = eligible.any(1) & (quiet_speed.max(1) < 500)
    fine = 16 - 4 * (tick // 32)
    half = x[r, fine, j, :2] - x[r, fine - 4, j, :2]
    coarse = np.linalg.norm(half, axis=1) * 2
    results = []
    for name, flag in dict(
        all=good,
        single=good & (many == 1),
        repeated=good & (many > 1),
        burst=good & burst,
        no_damage=safe,
        safe_single=safe & (many == 1),
        safe_burst=safe & burst,
        center=good & (tick % 8 >= 2) & (tick % 8 <= 6),
        moving=good & (speed[:, 0] > 100),
        t=good & (j < 5),
        ct=good & (j >= 5),
    ).items():
        for role, mask, z in [
            ("shooter", flag, speed),
            ("matched", flag & matched, speed),
            ("silent", flag & matched, quiet_speed),
        ]:
            if not mask.any():
                continue
            values = z[mask]
            v = values[:, 3]
            dip = (values[:, 1] + values[:, 5]) / 2 - v
            grp = pd.DataFrame(dict(series=series[mask], dip=dip)).groupby("series").dip.agg(["sum", "size"]).to_numpy()
            draw = np.random.default_rng(1616).integers(0, len(grp), (5000, len(grp)))
            top, bot = grp[draw].sum(1).T
            lo, hi = np.quantile(top / bot, [0.025, 0.975])
            base = dict(
                scope=name,
                role=role,
                events=len(v),
                windows=np.unique(r[mask]).size,
                series=len(grp),
                positive=(grp[:, 0] > 0).sum(),
                dip=dip.mean(),
                lower=lo,
                upper=hi,
                coarse=coarse[mask].mean() if role != "silent" else np.nan,
                missed_stop=((v < 40) & (coarse[mask] >= 80)).mean() if role != "silent" else np.nan,
            )
            for offset in range(-3, 4):
                u = values[:, offset + 3]
                results.append(
                    dict(
                        **base,
                        offset_ms=125 * offset,
                        mean=u.mean(),
                        median=np.median(u),
                        under40=(u < 40).mean(),
                        over140=(u > 140).mean(),
                        minus_shot=(u - v).mean(),
                    )
                )
    tab = pd.DataFrame(results)
    tab.to_csv(OUT / "finefire.csv", index=False)
    print(tab[tab.offset_ms == 0].round(3).to_string(index=False))
    print(tab[tab.role == "shooter"].pivot(index="scope", columns="offset_ms", values="mean").round(1))


if __name__ == "__main__":
    main()
