"""Development-only staggered speed reductions after opposing gunfire.

Use final 125 ms horizontal speed at -1, -0.5 and 0 s. At -0.5 the listener
is moving >=100 and the closest live teammate was moving >=100 at -1.
Compare teammate slowing >=75 units/s with a drop <=25. Outcome: listener
slows >=75 by cutoff, conditional on survival. Gunfire at ticks -63..-32
from a still-live enemy can overlap partner braking. No receipt inferred.
Match other rounds without replacement, same map, side, split, recent own
fire, outgoing and incoming potential sight. Range to nearest live firing
enemy, or nearest enemy for no-gunfire placebo. Shared threats confound.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from scipy.spatial import cKDTree


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    x = pose[:, 12]
    live = x[:, :, 5] > 0
    slots = np.arange(10)
    side = slots // 5
    speed = np.linalg.norm(pose[:, [8, 12, 16], :, :2] - pose[:, [7, 11, 15], :, :2], axis=3) * 8
    before, now, end = speed.transpose(1, 0, 2)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:, 2] > 0
    rival = side[:, None] != side
    ally = ~rival & (slots[:, None] != slots) & live[:, None, :]
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    nearest = np.where(ally, dist, np.inf).argmin(2)
    r, i = np.where(live & ally.any(2) & (now >= 100) & (pose[:, -1, :, 5] > 0))
    b = nearest[r, i]
    opp = rival[i] & live[r]
    active = opp & fire[r]
    shot = active.any(1)
    no_fire = ~(rival[i] & fire[r]).any(1)
    target = np.where(shot[:, None], active, opp)
    gap = np.where(target, dist[r, i], np.inf).min(1)
    view = np.load(OUT / "pastview-local.npz")["possible"][:, -2] & rival
    drop = before[r, b] - now[r, b]
    ok = (before[r, b] >= 100) & (dist[r, i, b] <= 1200) & (gap <= 2000) & (shot | no_fire)
    ok &= (speed[r, :, i].max(1) <= 350) & (speed[r, :2, b].max(1) <= 350)
    z = pd.DataFrame(
        dict(
            split=np.where(r < n, "scored", "extra"),
            side=side[i],
            map=d["map"].to_numpy()[r],
            rd=d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r],
            own=fire[r, i],
            partner_fire=fire[r, b],
            seen=view[r, :, i].any(1),
            sight=view[r, i].any(1),
            shot=shot,
            braked=drop >= 75,
            control=drop <= 25,
            prior=before[r, i],
            speed=now[r, i],
            partner=before[r, b],
            spacing=dist[r, i, b],
            distance=gap,
            x=x[r, i, 0],
            y=x[r, i, 1],
            height=x[r, i, 2],
            end=end[r, i],
            slowdown=now[r, i] - end[r, i],
            brake=now[r, i] - end[r, i] >= 75,
        )
    )
    z = z[ok].reset_index(drop=True)
    rows = []
    cols = ["prior", "speed", "partner", "spacing", "distance", "x", "y", "height"]
    for mode, scale in [
        ("basic", [80, 40, 80, 300, 350, 1200, 1200, 180]),
        ("local", [60, 30, 60, 200, 250, 600, 600, 100]),
        ("partner_fire", [80, 40, 80, 300, 350, 1200, 1200, 180]),
    ]:
        ids = []
        keys = ["split", "map", "side", "shot", "own", "seen", "sight"]
        if mode == "partner_fire":
            keys += ["partner_fire"]
        for _, f in z.groupby(keys):
            a = f[f.braked]
            b = f[f.control]
            if a.empty or b.empty:
                continue
            u = a[cols].to_numpy() / scale
            v = b[cols].to_numpy() / scale
            candidates = cKDTree(u).sparse_distance_matrix(cKDTree(v), 1, p=np.inf, output_type="ndarray")
            l, q = candidates["i"], candidates["j"]
            valid = a.rd.to_numpy()[l] != b.rd.to_numpy()[q]
            l, q = l[valid], q[valid]
            used = set()
            for k in np.argsort(((u[l] - v[q]) ** 2).sum(1)):
                first, second = a.index[l[k]], b.index[q[k]]
                if first not in used and second not in used:
                    ids.append([first, second])
                    used.update([first, second])
        pairs = np.asarray(ids)
        for split in ["pooled", "scored", "extra"]:
            for active in [True, False]:
                g = z.iloc[pairs[:, 0]]
                mask = g.shot == active
                if split != "pooled":
                    mask &= g.split == split
                for arm, indices in zip(["braked", "control"], pairs[mask].T, strict=True):
                    f = z.iloc[indices]
                    rows.append(
                        dict(
                            mode=mode,
                            split=split,
                            enemy_fire=active,
                            arm=arm,
                            pairs=len(f),
                            rounds=f.rd.nunique(),
                            brakes=f.brake.sum(),
                            **f[
                                [
                                    "brake",
                                    "prior",
                                    "speed",
                                    "end",
                                    "slowdown",
                                    "partner",
                                    "partner_fire",
                                    "spacing",
                                    "distance",
                                ]
                            ]
                            .mean()
                            .to_dict(),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "partnerbrake.csv", index=False, float_format="%.6f")
    print(df[(df.split == "pooled") | ((df["mode"] == "basic") & df.enemy_fire)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
