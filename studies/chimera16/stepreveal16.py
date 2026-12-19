"""Movement after blocked step onset, conditioned on the next visibility sample.

A sample 1..16 ticks after onset precedes the 16..32 tick response interval.
Blocked denotes static cover at sampled times only. Survivor selection and
movement creating openings prevent causal interpretation. Historical rows only.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    core = np.load(OUT / "pulsefeatures-local.npz")["core"]
    view = np.load(OUT / "pastview-local.npz")["possible"]
    clear = np.load(OUT / "sightpast-local.npy", mmap_mode="r")
    records = []
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        a, e = np.where(core[ix, :, 2] > 0)
        r = ix[a]
        i = e // 5
        j = (1 - i // 5) * 5 + e % 5
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as f:
            x = f["pose"][a, j, :, i]
            step = f["onset"][a, j]
        lag = step[:, 0].astype(int)
        t = 8 - (lag - 1) // 32
        delay = lag - (8 - t) * 32
        assert ((delay >= 1) & (delay <= 32)).all()
        reveal = view[r, t, i, j]
        blocked = ~clear[r, t, i, j].any(1)
        valid = (delay <= 16) & (reveal | blocked) & ~clear[r, t - 1, i, j].any(1)
        v = np.diff(x[:, :, 1:3], axis=1) * np.array([2, 4, 4])[None, :, None]
        speed = np.linalg.norm(v, axis=2)
        delta = step[:, 2:4] - x[:, 1, 1:3]
        dist = np.linalg.norm(delta, axis=1)
        unit = delta / dist[:, None].clip(min=1)
        side = abs((v * unit[:, None, ::-1] * [1, -1]).sum(2))
        approach = (v[:, 0] * unit).sum(1)
        angle = abs((np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) - x[:, 1, 4] + 180) % 360 - 180)
        valid &= (speed[:, 0] >= 80) & (dist >= 30)
        records.append(
            pd.DataFrame(
                dict(
                    series=series,
                    r=r,
                    i=i,
                    lag=lag,
                    delay=delay,
                    dist=dist,
                    angle=angle,
                    seen=reveal,
                    prior=speed[:, 0],
                    lateral=side[:, 0],
                    approach=approach,
                    early=speed[:, 1],
                    early_side=side[:, 1],
                    late=speed[:, 2],
                    late_side=side[:, 2],
                    brake=speed[:, 2] < 40,
                    sidestep=(side[:, 2] >= 80) & (side[:, 2] >= speed[:, 2] * 0.7071),
                    stable=(x[:, :, 0] == x[:, 1:2, 0]).all(1),
                )
            )[valid]
        )
    f = pd.concat(records).sort_values(["lag", "dist"]).drop_duplicates(["r", "i"])
    cols = [
        "prior",
        "lateral",
        "approach",
        "angle",
        "dist",
        "delay",
        "early",
        "early_side",
        "late",
        "late_side",
        "brake",
        "sidestep",
    ]
    out = []
    for group, mask in [("scored", f.r < n), ("extra", f.r >= n)]:
        for scope, subset in [("all", mask), ("stable_hp", mask & f.stable)]:
            g = f[subset]
            strata = pd.factorize(
                pd.MultiIndex.from_arrays(
                    [g.prior // 75, g.lateral // 80, g.approach // 120, g.dist // 400, g.angle // 30, (g.i >= 5)]
                )
            )[0]
            l = g.seen.to_numpy()
            yes = np.bincount(strata, weights=l)[strata]
            no = np.bincount(strata, weights=~l)[strata]
            for arm, w in [
                ("visible", l),
                ("blocked", ~l),
                ("matched_visible", l & (no > 0)),
                ("matched_blocked", (~l) * yes / no.clip(min=1)),
            ]:
                if not w.sum():
                    continue
                z = g[w > 0]
                out.append(
                    dict(
                        group=group,
                        scope=scope,
                        arm=arm,
                        links=len(z),
                        series=z.series.nunique(),
                        windows=z.r.nunique(),
                        mass=w.sum(),
                        **dict(zip(cols, np.average(g[cols].astype(float), weights=w, axis=0), strict=True)),
                    )
                )
    pd.DataFrame(out).to_csv(OUT / "stepreveal.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
