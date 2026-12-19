"""Does teammate sight at -0.5s precede turning toward an updated enemy bearing?

Freeze newer and last personally visible positions from the same origin.
Both positions come from historical replay data, not player belief reports.
Nearest control with replacement uses pre-response angles, motion, range
and staleness. Repeated links within series and nonrandom sight limit inference.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from scipy.spatial import cKDTree


def wrap(v):
    return (v + 180) % 360 - 180


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    x = h[:, -9:]
    view = np.load(OUT / "pastview-local.npz")["possible"]
    side = np.arange(10) // 5
    live = x[..., 5] > 0
    last = np.where(view[:, :7], np.arange(7)[None, :, None, None], -1).max(1)
    r, i, j = np.where((last >= 0) & ~view[:, 7] & live[:, 8, :, None] & live[:, 7, None, :] & (side[:, None] != side))
    t = last[r, i, j]
    ally = (side == side[i, None]) & (np.arange(10) != i[:, None]) & live[r, 7]
    v = view[r, 7, :, j] & ally
    seen = v.any(1)
    prior_sight = (view[r, 6, :, j] & ally).any(1)
    origin = x[r, 7, i, :2]

    def bearing(pos):
        delta = pos - origin
        return np.degrees(np.arctan2(delta[:, 1], delta[:, 0])), np.linalg.norm(delta, axis=1)

    old, od = bearing(x[r, t, j, :2])
    new, nd = bearing(x[r, 7, j, :2])
    yaw = x[r, 5:9, i, 3]
    eo = abs(wrap(old[:, None] - yaw))
    en = abs(wrap(new[:, None] - yaw))
    pref = np.diff(eo - en, axis=1)
    early, pre, post = pref.T
    sep = abs(wrap(new - old))
    prior_turn = abs(wrap(yaw[:, 2] - yaw[:, 1]))
    prox = np.linalg.norm(x[r, 7, :, :2] - origin[:, None], axis=2)
    nearest = np.where(ally, prox, np.inf).min(1)
    valid = ally.any(1) & (np.minimum(od, nd) >= 20)
    hidden = ~view[r, 8, i, j] & live[r, 8, j]
    f = np.column_stack(
        [
            eo[:, 2] / 25,
            en[:, 2] / 25,
            pre / 15,
            prior_turn / 25,
            sep / 20,
            np.log(nd.clip(min=1)),
            np.log(od.clip(min=1)),
            (7 - t) / 2,
            np.log(nearest.clip(min=1)),
            ally.sum(1) / 2,
        ]
    )
    out = []
    for group, flag in [("scored", r < n), ("extra", r >= n)]:
        for label, z in dict(
            all=valid,
            ten=sep >= 10,
            separated=sep >= 20,
            hidden=(sep >= 20) & hidden,
            fresh=(sep >= 20) & ~prior_sight,
            older=(sep >= 20) & (t <= 5),
        ).items():
            ok = valid & flag & z
            a = np.flatnonzero(ok & seen)
            b = np.flatnonzero(ok & ~seen)
            if not len(a) or not len(b):
                continue

            distance, ix = cKDTree(f[b]).query(f[a])
            strict = distance <= 2.5
            for arm, idx in [
                ("seen", a),
                ("no_sight", b),
                ("matched_seen", a[strict]),
                ("matched_control", b[ix[strict]]),
            ]:
                if not len(idx):
                    continue
                q = idx
                out.append(
                    dict(
                        group=group,
                        scope=label,
                        arm=arm,
                        links=len(q),
                        unique=len(np.unique(q)),
                        windows=len(np.unique(r[q])),
                        series=d.iloc[r[q]].series.nunique(),
                        separation=sep[q].mean(),
                        initial_new=en[q, 2].mean(),
                        initial_old=eo[q, 2].mean(),
                        age=((7 - t[q]) / 2).mean(),
                        prior_yaw=prior_turn[q].mean(),
                        early=early[q].mean(),
                        pre=pre[q].mean(),
                        post=post[q].mean(),
                        net=(post[q] - pre[q]).mean(),
                        new_gain=(en[q, 2] - en[q, 3]).mean(),
                        old_gain=(eo[q, 2] - eo[q, 3]).mean(),
                    )
                )
    pd.DataFrame(out).to_csv(OUT / "staleturn.csv", index=False)


if __name__ == "__main__":
    main()
