"""Competing early gunfire and delayed two-player discharges on quiet sides.
Eligibility uses the whole side at ages 0..31 and at least two alive now.
Any +1..31 firearm discharge invalidates the +32..192 pair. Distinct players
can first shoot on the same tick. Keep short rounds. Sight is a cutoff proxy.
Utility groups concern otherwise unobstructed, in-FOV enemy rays. Groups
partition separately within each axis and do not identify causal effects.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    live = development()[1][:n, -1, :, 5] > 0
    counts = np.load(OUT / "fireclock-local.npz")["counts"][:n, -1].reshape(n, 2, 5)
    r, s = np.where(~counts.any(2) & (live.reshape(n, 2, 5).sum(2) >= 2))
    own = 5 * s[:, None] + np.arange(5)
    rival = 5 * (1 - s[:, None]) + np.arange(5)
    lag = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[r[:, None], own]
    stop = round_limits(dev)[r]
    assert (lag <= stop[:, None]).all()
    times = np.sort(np.where(lag > 0, lag, 193), axis=1)
    t, u = times[:, :2].T
    early = t < 32
    pair = u <= 192
    delayed = pair & ~early
    assert len(r) == 20319 and delayed.sum() == 858
    z = np.load(OUT / "pastview-local.npz")
    rays = np.load(OUT / "sight-local.npy", mmap_mode="r")[:, -1].any(-1)
    index = (r[:, None, None], own[:, :, None], rival[:, None, :])
    static = rays[index]
    field = static & z["view"][:, -1][index]
    smoke = field & z["smoke"][:, -1][index]
    flash = field & (z["flash"][r[:, None], -1, own] > 0)[:, :, None]
    possible = z["possible"][:, -1]
    clear = possible[index]
    np.testing.assert_array_equal(clear, field & ~(smoke | flash))
    exposed = possible[r[:, None, None], rival[:, :, None], own[:, None, :]].any((1, 2))

    def any_ray(a):
        return a.any((1, 2))

    def coverage(a):
        return np.select(
            [(a.sum(1) >= 2).any(1), a.any(2).sum(1) >= 2, any_ray(a)], ["shared", "separate", "one"], default="none"
        )

    sees = any_ray(clear)
    blocked = any_ray(smoke)
    blinded = any_ray(flash)
    tier = np.select(
        [sees, blocked & blinded, blocked, blinded, any_ray(static)],
        ["possible", "smoke_flash", "smoke", "flash", "outside_fov"],
        default="no_ray",
    )
    axes = dict(
        all=np.repeat("all", len(r)),
        side=np.where(s == 0, "T", "CT"),
        tier=tier,
        static=coverage(static),
        field=coverage(field),
        potential=coverage(clear),
        direction=np.select([sees & exposed, sees, exposed], ["both", "sees", "seen"], default="neither"),
        utility=np.select([blocked & blinded, blocked, blinded], ["both", "smoke", "flash"], default="none"),
    )
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    rows = []
    for axis, v in axes.items():
        for group in np.unique(v):
            a = v == group
            both = a & pair
            ok = a & delayed
            rows.append(
                dict(
                    axis=axis,
                    group=group,
                    windows=a.sum(),
                    rounds=np.unique(rd[a]).size,
                    series=dev.series.iloc[r[a]].nunique(),
                    short=(a & (stop < 192)).sum(),
                    silent=(t[a] == 193).sum(),
                    single_late=((t[a] >= 32) & (t[a] <= 192) & ~pair[a]).sum(),
                    immediate=early[a].sum(),
                    immediate_rate=early[a].mean(),
                    early_pair=(early & both).sum(),
                    any_pair=both.sum(),
                    early_share=early[both].mean() if both.any() else np.nan,
                    delayed=ok.sum(),
                    delayed_rate=delayed[a].mean(),
                    delayed_given_no_early=delayed[a & ~early].mean() if (a & ~early).any() else np.nan,
                    median_first_tick=np.median(t[ok]) if ok.any() else np.nan,
                    median_gap=np.median(u[ok] - t[ok]) if ok.any() else np.nan,
                )
            )
    out = pd.DataFrame(rows)
    assert (out.windows == out.silent + out.single_late + out.immediate + out.delayed).all()
    assert (out.groupby("axis").delayed.sum() == 858).all()
    out.to_csv(OUT / "duoutility.csv", index=False)
    print(
        out[
            [
                "axis",
                "group",
                "windows",
                "immediate",
                "immediate_rate",
                "early_pair",
                "early_share",
                "delayed",
                "delayed_rate",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
