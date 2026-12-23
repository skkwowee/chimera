"""Within one player and clock compare cued rivals with similar uncued rivals.
Outcomes are exploratory associations after the cue window."""

import numpy as np
import pandas as pd
from crocoiteeuclasefiremotion16 import FILE, GRID, degrees, grid, sample
from crocoiteeuclasefirescore16 import OUT, development, score, units


def main():
    rows = []
    counts = []
    z = sample()
    d = development()[0]
    s, q, j, path = grid(z)
    with np.load(FILE) as f, np.load(GRID) as b:
        x = f["own"]
        t, u, v = b["t"], b["u"], b["v"]
        old = path[:, 2]
        angle = degrees(old)[t[:, None], u[:, None], v]
        fixed = old.copy()
        fixed[:, :, 3:5] = path[:, 0, :, 3:5]
        during = (degrees(fixed)[t[:, None], u[:, None], v] - angle).clip(-30, 30)
        dist = np.linalg.norm(old[t, u, None, :3] - old[t[:, None], v, :3], axis=2)
        alive = b["live"]
        exposure = x[:, :, 4] > 0
        shot = x[:, :, 7] > 0
        foot = x[:, :, 8] > 0
        truth = b["pair"]
        r, h = np.where(alive)
        delta = np.abs(angle[r, h, None] - angle[r])
        ratio = np.abs(np.log(dist[r, h, None].clip(1) / dist[r].clip(1)))
        cost = delta / 20 + ratio / np.log(2)
        close = (delta <= 20) & (ratio <= np.log(2))
        for label, cue in (("shot", shot), ("tight", shot), ("clean", shot), ("step", foot), ("visible", exposure)):
            valid = alive[r] & cue[r, h, None] & ~cue[r] & close
            if label != "visible":
                valid &= (~exposure[r]) & (~exposure[r, h, None])
            if label == "tight":
                valid &= (delta <= 8) & (ratio <= 0.25)
            if label == "clean":
                valid &= x[r, :, 9] == 0
            if label == "step":
                valid &= (dist[r] <= 1200) & ~shot[r] & ~shot[r, h, None]
            keep = valid.any(1)
            i, a = r[keep], h[keep]
            other = np.where(valid[keep], cost[keep], np.inf).argmin(1)

            def stats(k, i=i):
                return np.c_[
                    30 * x[i, k, 0],
                    during[i, k],
                    30 * x[i, k, 0] - during[i, k],
                    x[i, k, 1],
                    x[i, k, 5],
                    truth[i, k, 0],
                    truth[i, k, 6],
                    truth[i, k, 7],
                ]

            groups = units(dict(r=z["r"][s]), q[t[i]], dict(all=i >= 0))
            score(
                rows,
                d,
                groups,
                "development",
                label,
                dict(cue=stats(a), comparison=stats(other)),
                ["turn", "during", "change", "alignment", "new", "contact", "kill", "die"],
                "comparison",
            )
            counts.append(
                dict(
                    label=label,
                    pairs=len(i),
                    actors=len(np.unique(i)),
                    rounds=len(np.unique(q[t[i]])),
                    mean_angle_gap=delta[keep, other].mean(),
                    mean_log_distance_gap=ratio[keep, other].mean(),
                )
            )
    print(counts)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefirematched.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
