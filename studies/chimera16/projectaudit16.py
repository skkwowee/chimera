"""Audit projected clear rays against mirrored motion on development history.

Units are ordered live enemy pairs. Blocked requires all four current static
rays obstructed. Quiet pair excludes damage either way over the last two
seconds. Aim uses current eye-to-torso angle. Exclusive projections compare
forward-clear/mirror-blocked to the reverse, with the same cut and horizon.
Pair event is first firearm damage from viewer to target. Opening mass counts
only first firearm damage across all live pairs, sharing tied ticks. Rates
for 1-3 seconds use both the original and the event-free risk set. These are
descriptive rates, not visibility measurements or independent samples.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    d, h, _, _ = development()
    n = len(dev)
    keys = ["series", "demo", "round", "seconds"]
    np.testing.assert_array_equal(dev[keys], d.iloc[:n][keys])
    live = h[:n, -1, :, 5] > 0
    side = np.arange(10) // 5
    r, i, j = np.where(live[:, :, None] & live[:, None, :] & (side[:, None] != side))
    blocked = ~np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -1, i, j].any(1)
    past = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:].any(1)
    quiet = ~(past[r, i, j] | past[r, j, i])
    no_recent = ~past.any((1, 2))[r]
    theta = degrees(h[:n, -1])[r, i, j]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, i, j, 0]
    tick = np.where(gun > 0, gun, 999)
    first = np.full(n, 999)
    np.minimum.at(first, r, tick)
    opening = (tick == first[r]) & (tick <= 320)
    mass = opening / np.bincount(r, weights=opening, minlength=n)[r].clip(min=1)
    np.testing.assert_allclose(mass.sum(), (first <= 320).sum())
    projected = np.load(OUT / "projectray-local.npy", mmap_mode="r")[r, i, j]
    assert projected.shape == (len(r), 2, 2) and np.isin(projected, [0, 1]).all()
    series = pd.factorize(dev.series)[0][r]
    rows = []
    groups = dict(
        all=np.ones(len(r), bool),
        clear=~blocked,
        blocked=blocked,
        blocked_quiet=blocked & quiet,
        blocked_no_recent=blocked & no_recent,
        blocked_quiet_aim5=blocked & quiet & (theta <= 5),
        blocked_quiet_aim15=blocked & quiet & (theta <= 15),
        blocked_quiet_wide=blocked & quiet & (theta > 15),
    )
    for time, proj in (("250ms", projected[..., 0]), ("500ms", projected[..., 1]), ("either", projected.any(2))):
        f, m = proj.astype(bool).T
        for name, group in groups.items():
            by = []
            for pick in (group & f & ~m, group & m & ~f):
                total = np.bincount(series[pick], minlength=16)
                early = np.bincount(series[pick & (tick <= 64)], minlength=16)
                late = np.bincount(series[pick & (tick > 64) & (tick <= 192)], minlength=16)
                by.append((total, early / total.clip(min=1), late / total.clip(min=1)))
            overlap = (by[0][0] > 0) & (by[1][0] > 0)
            for label, mask in (("forward", f & ~m), ("mirror", m & ~f), ("both", f & m), ("neither", ~f & ~m)):
                k = mask & group
                if not k.any():
                    continue
                a = tick[k] <= 64
                b = (tick[k] > 64) & (tick[k] <= 192)
                risk = (~a).sum()
                rows.append(
                    dict(
                        projection=time,
                        subset=name,
                        clear=label,
                        pairs=k.sum(),
                        windows=np.unique(r[k]).size,
                        series=dev.series.iloc[r[k]].nunique(),
                        shared_series=overlap.sum(),
                        early_forward_higher=(overlap & (by[0][1] > by[1][1])).sum(),
                        late_forward_higher=(overlap & (by[0][2] > by[1][2])).sum(),
                        mean_angle=theta[k].mean(),
                        early=a.sum(),
                        late=b.sum(),
                        early_rate=a.mean(),
                        late_rate=b.mean(),
                        late_at_risk=risk,
                        late_conditional=b.sum() / risk if risk else np.nan,
                        opening_early=mass[k][a].sum(),
                        opening_late=mass[k][b].sum(),
                    )
                )
    table = pd.DataFrame(rows)
    for (_, name), g in table.groupby(["projection", "subset"]):
        mask = groups[name]
        assert g.pairs.sum() == mask.sum()
        assert g.early.sum() == (mask & (tick <= 64)).sum()
        assert g.late.sum() == (mask & (tick > 64) & (tick <= 192)).sum()
    print(
        table[(table.projection == "either") & table.clear.isin(["forward", "mirror"])].round(5).to_string(index=False)
    )
    table.to_csv(Path(__file__).with_name("development") / "projectaudit.csv", index=False)


if __name__ == "__main__":
    main()
