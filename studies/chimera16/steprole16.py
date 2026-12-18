"""Same-step AWP versus other listener. Descriptive survivor sample in development."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def observations(d):
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")
    view = np.load(OUT / "pastview-local.npz")["possible"]
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    pieces = []
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as z:
            onset, pose = z["onset"], z["pose"]
        a, b = np.where(onset[:, :, 0] > 0)
        t, k = np.where((pose[a, b, :, :, 0] > 0).all(1) & (np.arange(10) // 5 != b[:, None] // 5))
        a, b = a[t], b[t]
        x = pose[a, b, :, k]
        r = ix[a]
        lag = onset[a, b, 0].astype(int)
        assert ((lag >= 33) & (lag <= 128)).all()
        # Sample inventory at or before onset. Role means carrying, not necessarily aiming with an AWP.
        at = 16 - (lag + 31) // 32
        awp = inv[r, at, k, 6] > 0
        delta = onset[a, b, 2:] - x[:, 1, 1:4]
        dist = np.linalg.norm(delta, axis=1)
        bearing = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
        err = abs((x[:, :, 4] - bearing[:, None] + 180) % 360 - 180)
        rel = np.linalg.norm(x[:, :, :4][:, :, 1:] - onset[a, b, None, 2:], axis=2)
        pre_speed = 2 * np.linalg.norm(x[:, 1, 1:3] - x[:, 0, 1:3], axis=1)
        post_speed = 2 * np.linalg.norm(x[:, -1, 1:3] - x[:, 1, 1:3], axis=1)
        quiet = ~view[r, :, k, b].any(1) & ~fire[r, :, k].any(1) & ~fire[r, :, b].any(1)
        pieces.append(
            pd.DataFrame(
                dict(
                    r=r,
                    k=k,
                    b=b,
                    awp=awp,
                    quiet=quiet,
                    dist=dist,
                    angle=err[:, 1],
                    pre=err[:, 0] - err[:, 1],
                    post=err[:, 1] - err[:, -1],
                    early=err[:, 1] - err[:, 2],
                    late=err[:, 2] - err[:, -1],
                    pre_speed=pre_speed,
                    brake=pre_speed - post_speed,
                    retreat=rel[:, -1] - 2 * rel[:, 1] + rel[:, 0],
                    inside=dist <= onset[a, b, 1],
                )
            )
        )
    return pd.concat(pieces, ignore_index=True)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    obs = observations(d)
    ids = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []
    for band, selection in [("inside", obs.inside), ("outside", ~obs.inside & (obs.dist <= 1800))]:
        u = obs[selection]
        pairs = u[u.awp].merge(u[~u.awp], on=["r", "b"], suffixes=("_a", "_c"))
        pairs["gap"] = (
            abs(pairs.dist_a - pairs.dist_c) / 300
            + abs(pairs.angle_a - pairs.angle_c) / 30
            + abs(pairs.pre_speed_a - pairs.pre_speed_c) / 120
        )
        pairs = pairs.sort_values("gap").drop_duplicates(["r", "b", "k_a"])
        near = (
            (abs(pairs.dist_a - pairs.dist_c) <= 300)
            & (abs(pairs.angle_a - pairs.angle_c) <= 30)
            & (abs(pairs.pre_speed_a - pairs.pre_speed_c) <= 120)
        )
        for group, p in [("paired", pairs), ("matched", pairs[near]), ("quiet", pairs[pairs.quiet_a & pairs.quiet_c])]:
            if not len(p):
                continue
            for role, suffix in [("awp", "_a"), ("other", "_c")]:
                r = p.r.to_numpy()
                values = {
                    key: p[key + suffix].mean()
                    for key in ("dist", "angle", "pre", "early", "late", "post", "pre_speed", "brake", "retreat")
                }
                rows.append(
                    dict(
                        band=band,
                        group=group,
                        role=role,
                        count=len(r),
                        rounds=np.unique(ids[r]).size,
                        series=d.iloc[r].series.nunique(),
                        net=values["post"] - values["pre"],
                        **values,
                    )
                )
    result = pd.DataFrame(rows)
    print(result.round(2).to_string(index=False))
    # Score once per forecast for the side with more living AWPs under parity.
    live = h[:n, -1, :, 5] > 0
    awp = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:n, -1, :, 6] > 0

    def diff(x):
        return x[:, :5].sum(1) - x[:, 5:].sum(1)

    adv = diff(awp)
    parity = (diff(live) == 0) & (adv != 0)
    u = obs[obs.r < n]
    r = u.r.to_numpy()
    u = u[parity[r] & live[r, u.k] & (awp[r, u.k] == u.awp) & ((adv[r] > 0) == (u.k < 5))]
    o = u[u.inside & u.awp].sort_values("dist").drop_duplicates("r")
    alt = u[~u.r.isin(o.r)]
    other = alt[alt.inside & ~alt.awp]
    outside = alt[~alt.inside & alt.awp & (alt.dist <= 1800)]
    for name, q, band in [
        ("all", o, "inside"),
        ("turn", o[o.post >= 10], "inside"),
        ("below10", o[o.post < 10], "inside"),
        ("other_only", other, "inside"),
        ("far", outside, "outside"),
    ]:
        r = q.r.unique()
        if not len(r):
            continue
        y = d.win.to_numpy()[r]
        row = dict(
            band=band,
            role="advantaged",
            group=name,
            count=len(r),
            rounds=np.unique(ids[r]).size,
            series=d.iloc[r].series.nunique(),
            win=np.where(adv[r] > 0, y, 1 - y).mean(),
        )
        for split in ("teams", "maps"):
            p = np.load(OUT / f"conversion-{split}-local.npz")["current_awp"][r]
            row[split] = np.where(adv[r] > 0, p, 1 - p).mean()
            gap = np.where(adv[r] > 0, y - p, p - y)
            group = d.series.to_numpy()[r]
            row[split + "_negative_series"] = sum(gap[group == g].mean() < 0 for g in np.unique(group))
            row[split + "_round_gap"] = pd.Series(gap).groupby(ids[r]).mean().mean()
        rows.append(row)
        print(row)
    pd.DataFrame(rows).to_csv(OUT / "steprole.csv", index=False)


if __name__ == "__main__":
    main()
