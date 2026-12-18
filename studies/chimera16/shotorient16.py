"""All ten listener positions, first firing bin after quiet, frozen yaw target.

Equal half-second turns immediately before, during and after a firing bin.
Strict controls exclude observer damage/return fire and sampled exposure.
No individual sound receipts; a blocked source can still be communicated.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def events(h, n):
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:n] > 0
    contact = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:] > 0
    view = np.load(OUT / "pastview-local.npz")["possible"][:n, -5:]
    rays = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:n, -5:]
    h = h[:n, -5:]
    rows = []
    for t in (1, 2):
        onset = fire[:, t] & ~fire[:, :t].any(1)
        live = h[:, t + 1, :, 5] > 0
        listener = h[:, t + 2, :, 5] > 0
        r, i, j = np.where(listener[:, :, None] & live[:, None, :] & onset[:, None, :] & ~np.eye(10, dtype=bool))
        src = h[r, t + 1, j, :3]
        dst = h[r, t + 1, i, :3]
        bearing = np.rad2deg(np.arctan2(src[:, 1] - dst[:, 1], src[:, 0] - dst[:, 0]))
        yaw = h[r, t - 1 : t + 3, i, 3]
        err = abs((yaw - bearing[:, None] + 180) % 360 - 180)
        before, during, after = -np.diff(err, axis=1).T
        seen = view[r, t - 1 : t + 3, i, j].any(1)
        visible = view[r, t - 1 : t + 3, i].any((1, 2))
        hurt = contact[r, t - 1 : t + 2, :, i].any((1, 2))
        return_fire = fire[r, t - 1 : t + 2, i].any(1)
        dealt = contact[r, t - 1 : t + 2, i].any((1, 2))
        isolated = fire[r, t - 1 : t + 2].any(1).sum(1) == 1
        rows.append(
            pd.DataFrame(
                dict(
                    window=r,
                    slot=i,
                    source=j,
                    bin=t,
                    enemy=i // 5 != j // 5,
                    distance=np.linalg.norm(src - dst, axis=1),
                    seen=seen,
                    blocked=~rays[r, t - 1 : t + 3, i, j].any((1, 2)),
                    visible=visible,
                    hurt=hurt,
                    dealt=dealt,
                    shot=return_fire,
                    isolated=isolated,
                    prior=before,
                    during=during,
                    post=after,
                    initial=err[:, 1],
                )
            )
        )
    return pd.concat(rows, ignore_index=True)


def main():
    dev = load_forecasts()[0]
    _, h, _, _ = development()
    f = events(h, len(dev))
    f["series"] = dev.series.to_numpy()[f.window]
    f["side"] = np.where(f.slot < 5, "T", "CT")
    assert f.slot.nunique() == 10
    clean = ~(f.hurt | f.dealt)
    hidden = ~f.seen & clean
    quiet = ~f.visible & clean & ~f.shot
    rows = []
    for scope, flag in dict(
        all=f.enemy,
        visible=f.enemy & f.seen,
        hurt=f.enemy & f.hurt,
        hidden=f.enemy & hidden,
        quiet=f.enemy & quiet,
        blocked=f.enemy & quiet & f.blocked,
        isolated=f.enemy & quiet & f.isolated,
        ally=~f.enemy & quiet,
    ).items():
        for name, region in dict(
            all=f.distance > 0,
            near=f.distance <= 1000,
            mid=(f.distance > 1000) & (f.distance <= 1800),
            far=f.distance > 1800,
        ).items():
            g = f[flag & region]
            for who, sub in [("all", g), *g.groupby("side"), *g.groupby("slot")]:
                if not len(sub):
                    continue
                delta = sub.post - sub.prior
                by = delta.groupby(sub.series).agg(["sum", "size"]).to_numpy()
                draw = np.random.default_rng(1616).integers(0, len(by), (2000, len(by)))
                a, b = by[draw].sum(1).T
                lo, hi = np.quantile(a / b, [0.025, 0.975])
                rows.append(
                    dict(
                        scope=scope,
                        distance=name,
                        listener=who,
                        links=len(sub),
                        windows=sub.window.nunique(),
                        series=len(by),
                        positive=(by[:, 0] > 0).sum(),
                        prior=sub.prior.mean(),
                        during=sub.during.mean(),
                        post=sub.post.mean(),
                        gain=delta.mean(),
                        lower=lo,
                        upper=hi,
                        prior15=(sub.prior >= 15).mean(),
                        post15=(sub.post >= 15).mean(),
                        initial=sub.initial.mean(),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "shotorient.csv", index=False)
    print(
        table[(table.listener == "all") | ((table.scope == "quiet") & (table.distance == "near"))]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
