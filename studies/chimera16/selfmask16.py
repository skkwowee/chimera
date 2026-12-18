"""Development audit of own fire and orientation around hidden step onsets.

Pulse pairs survive to cutoff, inside demo radius and blocked by map rays
at onset. Own fire in the same 32-tick bin can precede or follow the step.
The prior bin ends strictly before onset. Geometry adjustment reweights
quiet controls to fired counts within 15-degree and 200-unit strata.
Matched_pre adds 5-degree bins of rounded prior gain. Late_in_bin restricts
step onsets to the final 8 ticks of the bin. Source_quiet_hidden excludes
source fire or sampled possible visibility over the last two seconds.
Yaw gains toward fixed source bearing clipped to +/-90 degrees per interval.
This tests association only. Neither hearing nor masking is observed.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def main():
    with np.load(OUT / "pulsefeatures-local.npz") as p:
        x = p["core"]
        r, e = np.where((x[:, :, 2] > 0) & (x[:, :, 4] * 128 < 96))
        lag = (x[r, e, 4] * 128).astype(int)
        angle = np.degrees(np.arccos(x[r, e, 5].clip(-1, 1)))
        distance = -700 * np.log(x[r, e, 3])
        pre = p["before"][r, e, 1] * 90
        post = p["actual"][r, e, 1] * 90
        alt = p["bearing"][r, e, 1] * 90
    i = e // 5
    j = 5 * (1 - i // 5) + e % 5
    k = 3 - lag // 32
    assert ((lag >= 33) & (k >= 1) & (k <= 2)).all()
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    own = fire[r, k, i] > 0
    prior = fire[r, k - 1, i] > 0
    clean = ~fire[r, :, j].any(1) & ~np.load(OUT / "pastview-local.npz")["possible"][r, -5:, i, j].any(1)
    z = pd.DataFrame(
        dict(
            own=own,
            prior=prior,
            angle=angle,
            dist=distance,
            pre=pre,
            post=post,
            net=post - pre,
            other=alt,
            toward=post > 13.5,
            away=post < -13.5,
        )
    )
    z["stratum"] = (angle // 15) * 10 + distance // 200
    rows = []
    for scope, use in [("all", lag > 0), ("source_quiet_hidden", clean), ("late_in_bin", lag % 32 <= 7)]:
        for previous in [0, 1]:
            g = z[use & (prior == previous)]
            n = g.groupby("stratum").own.transform("sum")
            m = g.groupby("stratum").own.transform("size") - n
            q = g.groupby(["stratum", g.pre.round().floordiv(5)])["own"]
            a = q.transform("sum")
            b = q.transform("size") - a
            for mode, weights in [
                ("raw", np.ones(len(g))),
                ("matched_pre", np.where(g.own, b > 0, a / b.clip(lower=1))),
                ("matched", np.where(g.own, m > 0, n / m.clip(lower=1))),
            ]:
                for fired in [0, 1]:
                    w = weights * (g.own.to_numpy() == fired)
                    if w.sum() == 0:
                        continue
                    cols = ["angle", "dist", "pre", "post", "net", "other", "toward", "away"]
                    rows.append(
                        dict(
                            scope=scope,
                            mode=mode,
                            prior=previous,
                            own=fired,
                            pairs=(w > 0).sum(),
                            **dict(zip(cols, np.average(g[cols], axis=0, weights=w), strict=True)),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "selfmask.csv", index=False, float_format="%.6f")
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
