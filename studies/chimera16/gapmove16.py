"""First discharger movement on frozen .30 multi_state warnings.
Still <20 XY units/s over 8 ticks, walking is moving with walk flag,
running proxy is moving without that flag (includes crouch or braking).
Reported timing is until first future weapon_fire, not damage. Chance is
the mean fraction of living candidates per call, equal weight per warning.
Actor and side are known retrospectively only. Target requires timely
unique first shot and unique matching first firearm damage pair.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d = load_forecasts()[0]
    h = development()[1]
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gapname-{split}-local.npz")
        r = z["r"]
        x = h[r, -1]
        live = x[:, :, 5] > 0
        np.testing.assert_array_equal(pose[r, -1, :, 5], x[:, :, 5])
        speed = 8 * np.linalg.norm(x[:, :, :2] - pose[r, -2, :, :2], axis=2)
        walk = x[:, :, 10] > 0
        fire = np.load(OUT / "nextfire-local.npy")[r]
        fire = np.where(fire > 0, fire, 193)
        t = fire.min(1)
        actor = fire.argmin(1)
        a = np.arange(len(r))
        unique = (t <= 192) & ((fire == t[:, None]).sum(1) == 1)
        assert live[a, actor][unique].all()
        target = z["target"]
        assert (unique[target] & (t[target] >= 32)).all()
        side = live & (np.arange(10) // 5 == actor[:, None] // 5)
        pred = z["forward"][:, 0]
        for scope, m in dict(
            unique=unique,
            too_fast=unique & (t < 32),
            half_to_one=unique & (t >= 32) & (t < 64),
            one_plus=unique & (t >= 64),
            target=target,
        ).items():
            for label, g in dict(
                still=speed < 20,
                walking=(speed >= 20) & walk,
                running=(speed >= 20) & ~walk,
                fast=speed >= 160,
                walk_flag=walk,
            ).items():
                take = m & g[a, actor]
                chance = (g & live).sum(1) / live.sum(1)
                same = (g & side).sum(1) / side.sum(1)
                delta = g[a, actor] * 1.0 - chance
                by = pd.Series(delta[m]).groupby(d.series.to_numpy()[r[m]]).agg(["sum", "size"]).to_numpy()
                draw = by[np.random.default_rng(16).integers(len(by), size=(5000, len(by)))].sum(1)
                lo, hi = np.quantile(draw[:, 0] / draw[:, 1], [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        group=label,
                        calls=len(r),
                        silent=(t > 192).sum(),
                        tied=((t <= 192) & ~unique).sum(),
                        unique=m.sum(),
                        shooters=take.sum(),
                        rate=take[m].mean(),
                        candidate_rate=chance[m].mean(),
                        same_side_rate=same[m].mean(),
                        diff=delta[m].mean(),
                        low=lo,
                        high=hi,
                        forward_correct=(take & (pred == actor)).sum(),
                        targets=(take & target).sum(),
                        lead=np.median(t[take]) / 64 if take.any() else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapmove.csv", index=False)
    print(
        out.query("scope in ['unique','target'] or (split=='maps' and group=='still')").round(4).to_string(index=False)
    )


if __name__ == "__main__":
    main()
