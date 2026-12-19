"""Development-only delayed teammate acquisition after a gap in potential sight.

At t-0.5 only A sees E. At t nobody on A's side sees E, A remains alive.
Choose B as nearest other live teammate to E at t. Measure B seeing E at
t+0.5, including failures from subsequent deaths. Controls have no team
sight at either snapshot. Use identical map, side and prior/current B-E
static ray availability. Match without replacement across rounds on B-E
distance, height, horizontal aim error, prior yaw gain and both speeds.
Yaw gain is toward fixed E position at t-0.5 from B at t, among survivors.
Restrict to final three eligible t frames. A is always nearest opponent of
E by 3D range at t, B second nearest. Match A-to-B and A-to-E distance.
Fire is measured at t-31..t. Fight matches A,B,E fire flags exactly.
Silent excludes all ten players firing. Additional no-contact controls
exclude E seeing A or B at either frame and recent HP loss among the trio.
All frames through cutoff only. Counts can cluster by round. No claim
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
    for k in range(5, 8):
        r, e = np.where(live[:, k] & (count[:, k] == 0) & (count[:, k - 1] <= 1))
        prior = count[r, k - 1, e] == 1
        a = observer[r, k - 1, e]
        pool = live[r, k] & (slots // 5 != e[:, None] // 5)

        dist = np.linalg.norm(x[r, k, :, :3] - x[r, k, e, None, :3], axis=2)
        first = np.where(pool, dist, np.inf).argmin(1)
        keep = (pool.sum(1) >= 2) & (~prior | (first == a))
        a = first
        b = np.where(pool & (slots != a[:, None]), dist, np.inf).argmin(1)
        use = keep & (dist[np.arange(len(r)), b] <= 1600)
        r, e, a, b, prior = [v[use] for v in [r, e, a, b, prior]]
        now = x[r, k, b, :3]
        source = x[r, k, e, :3]
        delta = x[r, k - 1, e, :3] - now
        theta = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
        err = abs((theta[:, None] - x[r, k - 1 : k + 2, b, 3] + 180) % 360 - 180)
        raw = sight[r, k + 1, b, e]
        survivor = live[r, k + 1, b] & live[r, k + 1, e]
        assert not (raw & ~survivor).any()
        shots = fire[r, k - 5] > 0
        silent = ~shots.any(1)
        row = np.arange(len(r))
        reverse = sight[r, k, e, a] | sight[r, k - 1, e, a] | sight[r, k, e, b] | sight[r, k - 1, e, b]
        damage = np.zeros(len(r), bool)
        for slot in [a, b, e]:
            damage |= x[r, k, slot, 5] < x[r, k - 1, slot, 5]
        fight = 4 * shots[row, a] + 2 * shots[row, b] + shots[row, e]
        parts = dict(
            silent=silent,
            fight=fight,
            reverse=reverse,
            damage=damage,
            observer_target=np.linalg.norm(x[r, k, a, :3] - source, axis=1),
            observer_teammate=np.linalg.norm(x[r, k, a, :3] - now, axis=1),
            observer_fire=shots[row, a],
            target_fire=shots[row, e],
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
    for label, source, extra in [
        ("baseline", z, []),
        ("proximity", z, []),
        ("fight", z, ["fight"]),
        ("fight_reverse", z, ["fight", "reverse", "damage"]),
        ("silent", z[z.silent], []),
        ("no_contact", z[z.silent & ~z.reverse & ~z.damage], []),
        ("active", z[z.fight > 0], ["fight"]),
    ]:
        ids = []
        match_cols = cols + ["radial"]
        scale = [200, 100, 25, 20, 100, 100, 70]
        if label != "baseline":
            match_cols += ["observer_target", "observer_teammate"]
            scale += [200, 250]
        for _, g in source.groupby(["map", "side", "split", "ray", "prev_ray"] + extra):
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
        if not ids:
            continue
        matched = np.asarray(ids)
        for split in ["pooled", "scored", "extra"]:
            m = matched if split == "pooled" else matched[z.split.to_numpy()[matched[:, 0]] == split]
            for arm, ix in zip(["prior", "control"], m.T, strict=True):
                frame = z.loc[ix]
                if not len(frame):
                    continue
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
                        **frame[
                            cols
                            + [
                                "observer_target",
                                "observer_teammate",
                                "observer_fire",
                                "target_fire",
                                "reverse",
                                "damage",
                            ]
                        ]
                        .mean()
                        .to_dict(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "handoffmatch.csv", index=False, float_format="%.6f")
    print(out[out.split == "pooled"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
