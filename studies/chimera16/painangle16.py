"""Direction of survivor movement after the last recorded hit per shooter.
Use frozen pre-hit locations for both shooter and alternate enemy.
Skip the event-containing 125 ms bin. All observations end at or before cutoff.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    data = np.load(OUT / "spraypast-local.npy")
    age = data[..., 0] - 1
    r, i = np.where((age >= 32) & (age <= 95))
    j = data[r, i, 1].astype(int)
    alive = data[r, i, 3] == 0
    assert (i // 5 != j // 5).all()
    t = 16 - age[r, i] // 8
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    before = fine[r, t - 1]
    src = before[:, :, :2]
    a = np.arange(len(r))
    seq = t[:, None] + np.arange(-4, 4)
    assert seq.min() >= 0 and seq.max() <= 16
    p = fine[r[:, None], seq, j[:, None]]
    disp = src - p[:, 3, None, :2]
    dist = np.linalg.norm(disp, axis=2)
    bearing = np.degrees(np.arctan2(disp[:, :, 1], disp[:, :, 0]))

    def error(k):
        return abs((bearing - p[:, k, None, 3] + 180) % 360 - 180)

    angle = error(3)
    valid = (before[..., 5] > 0) & (np.arange(10) // 5 == i[:, None] // 5) & (np.arange(10) != i[:, None]) & (dist > 1)
    gap = abs(dist - dist[a, i, None])
    orient = abs(angle - angle[a, i, None])
    alt = np.where(valid, gap / 300 + orient / 30, np.inf).argmin(1)
    survived = (p[..., 5] > 0).all(1)
    good = (
        alive
        & survived
        & (before[a, i, 5] > 0)
        & (dist[a, i] > 1)
        & (np.linalg.norm(np.diff(p[:, :, :2], axis=1), axis=2).max(1) < 62.5)
    )
    match = good & valid.any(1)
    close = match & (gap[a, alt] <= 300) & (orient[a, alt] <= 30)
    live = h[r, -1, j, 5] > 0
    won = d.win.to_numpy()[r] == (j < 5)
    series = d.series.to_numpy()[r]
    uid = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    rows = []
    for part, sub in [("scored", r < n), ("extra", r >= n), ("pooled", r >= 0)]:
        for label, flag in [
            ("all", good),
            ("paired", match),
            ("close", close),
            ("close_live", close & live),
            ("offaxis", close & (angle[a, i] >= 20)),
            (
                "separated",
                close & (angle[a, i] >= 20) & (abs((bearing[a, i] - bearing[a, alt] + 180) % 360 - 180) >= 30),
            ),
            ("tight", close & (angle[a, i] >= 20) & (orient[a, alt] <= 10)),
        ]:
            use = flag & sub
            if not use.any():
                continue
            item = dict(
                group=part,
                sample=label,
                hits=sub.sum(),
                nonlethal=(alive & sub).sum(),
                valid_through_post=(alive & survived & sub).sum(),
                alive_cutoff=(alive & live & sub).sum(),
                pairs=use.sum(),
                windows=np.unique(r[use]).size,
                rounds=np.unique(uid[use]).size,
                series=np.unique(series[use]).size,
                victim_win=won[use].mean(),
                nonlethal_win=won[alive & sub].mean(),
            )
            for name, q in [("shooter", i), ("other", alt)]:
                if name == "other" and label == "all":
                    continue
                unit = disp[a, q] / dist[a, q, None].clip(min=1)

                def retreat(k, l, unit=unit):
                    return ((p[:, k, :2] - p[:, l, :2]) * unit).sum(1)

                for key, z in dict(
                    range=dist[a, q],
                    angle=angle[a, q],
                    prior_turn=error(0)[a, q] - error(3)[a, q],
                    turn=error(4)[a, q] - error(7)[a, q],
                    prior_out=retreat(0, 3),
                    out=retreat(4, 7),
                ).items():
                    item[name + "_" + key] = z[use].mean()
            if label != "all":
                for k in ("turn", "out"):
                    item[k + "_contrast"] = sum(
                        sign * (item[s + "_" + k] - item[s + "_prior_" + k])
                        for sign, s in [(1, "shooter"), (-1, "other")]
                    )
            rows.append(item)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "painangle.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
