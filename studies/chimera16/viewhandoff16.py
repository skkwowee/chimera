"""Development-only delayed teammate acquisition after a gap in potential sight.

At t-0.5 only A sees E. At t nobody on A's side sees E, A remains alive.
Choose B as nearest other live teammate to E at t. Measure B seeing E at
t+0.5, including failures from subsequent deaths. Controls have no team
sight at either snapshot. Use identical map, side and prior/current B-E
static ray availability. Match without replacement across rounds on B-E
distance, height, horizontal aim error, prior yaw gain and both speeds.
Yaw gain is toward fixed E position at t-0.5 from B at t, among survivors.
Silent restricts to t in the last 1.5s, no gunfire by anyone in ticks
t-31..t and adds radial closing to matching. All frames are at or before cutoff. Counts may cluster by round. No claim
of real perception, communication, coordination or causality.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from scipy.spatial import cKDTree


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    x = h[:, -9:]
    live = x[..., 5] > 0
    slots = np.arange(10)
    with np.load(OUT / "pastview-local.npz") as cache:
        sight = cache["possible"] & (slots[:, None] // 5 != slots // 5)
    rays = np.load(OUT / "sightpast-local.npy", mmap_mode="r")
    count = sight.sum(2)
    observer = sight.argmax(2)
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    pieces = []
    for k in range(1, 8):
        r, e = np.where(live[:, k] & (count[:, k] == 0) & (count[:, k - 1] <= 1))
        prior = count[r, k - 1, e] == 1
        a = observer[r, k - 1, e]
        pool = live[r, k] & (slots // 5 != e[:, None] // 5)
        pool &= ~(prior[:, None] & (slots == a[:, None]))
        dist = np.linalg.norm(x[r, k, :, :3] - x[r, k, e, None, :3], axis=2)
        # Require a second living teammate in controls as well.
        keep = (pool.sum(1) >= np.where(prior, 1, 2)) & (~prior | live[r, k, a])
        b = np.where(pool, dist, np.inf).argmin(1)
        use = keep & (dist[np.arange(len(r)), b] <= 1600)
        r, e, b, prior = [v[use] for v in [r, e, b, prior]]
        now = x[r, k, b, :3]
        source = x[r, k, e, :3]
        delta = x[r, k - 1, e, :3] - now
        theta = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
        err = abs((theta[:, None] - x[r, k - 1 : k + 2, b, 3] + 180) % 360 - 180)
        raw = sight[r, k + 1, b, e]
        survivor = live[r, k + 1, b] & live[r, k + 1, e]
        assert not (raw & ~survivor).any()
        silent = ~fire[r, k - 5].any(1) if k >= 5 else np.zeros(len(r), bool)
        parts = dict(
            silent=silent,
            radial=np.linalg.norm(x[r, k - 1, b, :3] - x[r, k - 1, e, :3], axis=1)
            - np.linalg.norm(source - now, axis=1),
            r=r,
            side=b // 5,
            prior=prior,
            ray=rays[r, k, b, e].any(1),
            prev_ray=rays[r, k - 1, b, e].any(1),
            distance=np.linalg.norm(source - now, axis=1),
            height=abs(source[:, 2] - now[:, 2]),
            angle=err[:, 1],
            pre=err[:, 0] - err[:, 1],
            speed=np.linalg.norm(now - x[r, k - 1, b, :3], axis=1) * 2,
            target_speed=np.linalg.norm(source - x[r, k - 1, e, :3], axis=1) * 2,
            acquire=raw,
            turn=np.where(survivor, err[:, 1] - err[:, 2], np.nan),
        )
        pieces.append(pd.DataFrame(parts))
    z = pd.concat(pieces, ignore_index=True)
    z["round_id"] = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[z.r]
    z["map"] = d["map"].to_numpy()[z.r]
    z["split"] = np.where(z.r < n, "scored", "extra")
    cols = ["distance", "height", "angle", "pre", "speed", "target_speed"]
    rows = []
    for label, scale in [
        ("broad", [200, 100, 25, 20, 100, 100]),
        ("tight", [100, 60, 15, 10, 60, 60]),
        ("silent", [100, 60, 15, 10, 60, 60, 40]),
    ]:
        ids = []
        source = z[z.silent] if label == "silent" else z
        match_cols = cols + ["radial"] if label == "silent" else cols
        for _, g in source.groupby(["map", "side", "split", "ray", "prev_ray"]):
            l = g[g.prior]
            q = g[~g.prior]
            if l.empty or q.empty:
                continue
            u = l[match_cols].to_numpy() / scale
            v = q[match_cols].to_numpy() / scale
            cost, j = cKDTree(v).query(u, k=min(32, len(v)), p=np.inf, distance_upper_bound=1)
            cost = cost.reshape(len(u), -1)
            j = j.reshape(len(u), -1)
            i, t = np.where(np.isfinite(cost))
            b = j[i, t]
            ok = l.round_id.to_numpy()[i] != q.round_id.to_numpy()[b]
            i, b = i[ok], b[ok]
            used = set()
            for p in np.argsort(((u[i] - v[b]) ** 2).sum(1)):
                a, c = l.index[i[p]], q.index[b[p]]
                if a not in used and c not in used:
                    ids.append((a, c))
                    used.update([a, c])
        matched = np.asarray(ids)
        for split in ["pooled", "scored", "extra"]:
            m = matched if split == "pooled" else matched[z.split.to_numpy()[matched[:, 0]] == split]
            for arm, ix in zip(["prior", "control"], m.T, strict=True):
                frame = z.loc[ix]
                rows.append(
                    dict(
                        mode=label,
                        split=split,
                        arm=arm,
                        cases=len(frame),
                        rounds=frame.round_id.nunique(),
                        acquired=frame.acquire.sum(),
                        rate=frame.acquire.mean(),
                        turn=frame.turn.mean(),
                        survivors=frame.turn.count(),
                        **frame[cols].mean().to_dict(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "viewhandoff.csv", index=False, float_format="%.6f")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
