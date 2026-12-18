"""An anchor 0.5 s before cutoff, comparing movement in the next 0.5 s.
Recent fire is the 32 ticks through anchor, quiet means nobody fired.
Main direction and speed use final 125 ms, relative to initial 125 ms.
Also report average half-second motion and transient brakes. No inference
of who heard shots. All slots eligible, require survival through cutoff.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def motion(initial, v):
    angle = np.rad2deg(np.arctan2(initial[:, 0] * v[:, 1] - initial[:, 1] * v[:, 0], (initial * v).sum(1)))
    stop = np.linalg.norm(v, axis=1) < 40
    return dict(
        stop=stop,
        straight=~stop & (abs(angle) < 45),
        left=~stop & (angle >= 45),
        right=~stop & (angle <= -45),
        reverse=~stop & (abs(angle) >= 135),
    )


def main():
    base = OUT.parent / "chimera12"
    scored = pd.read_csv(base / "rows.csv")
    d = pd.concat([scored, pd.read_csv(base / "extra/rows.csv")], ignore_index=True)
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:, -2] > 0
    v = np.diff(pose[:, 10:, :, :2], axis=1) * 8
    speed = np.linalg.norm(v, axis=3)
    r, i = np.where((pose[:, 10:, :, 5] > 0).all(1) & (speed.max(1) < 500) & (speed[:, 1] >= 80))
    assert len(np.unique(i)) == 10
    start = v[r, 1, i]
    end = v[r, -1, i]
    avg = v[r, 2:, i].mean(1)
    before = speed[r, 1, i]
    braking = speed[r, 0, i] - before
    own = fire[r, i]
    enemy = fire[r] & (np.arange(10) // 5 != i[:, None] // 5)
    rivals = np.arange(10) // 5 != i[:, None] // 5
    enemy_pos = np.where((pose[r, 12, :, 5] > 0)[..., None], pose[r, 12, :, :3], pose[r, 8, :, :3])
    gap = np.linalg.norm(enemy_pos - pose[r, 12, i, None, :3], axis=2)
    near = (enemy & (gap <= 1000)).any(1)
    prox = (rivals & (gap <= 1000) & (pose[r, 8, :, 5] > 0)).any(1)
    quiet = ~fire[r].any(1)
    metrics = dict(
        speed=before,
        braking=braking,
        **motion(start, end),
        any_stop=(speed[r, 2:, i] < 40).any(1),
        **{"path_" + k: x for k, x in motion(start, avg).items()},
        final=np.linalg.norm(end, axis=1),
    )
    values = np.column_stack(list(metrics.values())).astype(float)
    assert (values[:, 2:6].sum(1) == 1).all()
    group = (
        pd.DataFrame(
            dict(map=d["map"].to_numpy()[r], ct=i >= 5, speed=before // 20, brake=np.floor((braking + 15) / 30))
        )
        .groupby(["map", "ct", "speed", "brake"])
        .ngroup()
        .to_numpy()
    )
    ser = d.series.to_numpy()[r]
    rows = []
    for split, scope in [("scored", r < len(scored)), ("extra", r >= len(scored))]:
        for label, mask in dict(
            own=own,
            enemy=~own & enemy.any(1),
            enemy_near=~own & near,
            enemy_far=~own & ~near & enemy.any(1),
            ally_only=~own & ~enemy.any(1) & ~quiet,
            any_fire=~quiet,
        ).items():
            for sub, k in dict(
                all=scope,
                nearby_undamaged=scope & prox & (pose[r, 8, i, 5] == pose[r, 12, i, 5]),
                fast=scope & (before >= 160),
                braking=scope & (braking >= 40),
                steady=scope & (abs(braking) < 20),
                undamaged=scope & (pose[r, 8, i, 5] == pose[r, 12, i, 5]),
            ).items():
                a = k & mask
                b = k & quiet
                na = np.bincount(group[a], minlength=group.max() + 1)
                nb = np.bincount(group[b], minlength=len(na))
                # Reweight quiet observations to the exposed distribution over
                # map, side, 20 unit/s speed bins and 30 unit/s braking bins.
                for arm, use, weight in [
                    ("raw", a, a),
                    ("raw_quiet", b, b),
                    ("fire", a & (nb[group] > 0), a),
                    ("matched_quiet", b & (na[group] > 0), na[group] / nb[group].clip(min=1)),
                ]:
                    if not use.any():
                        continue
                    w = weight[use].astype(float)
                    estimates = w @ values[use] / w.sum()
                    rows.append(
                        dict(
                            split=split,
                            cue=label,
                            scope=sub,
                            arm=arm,
                            n=use.sum(),
                            effective=w.sum() ** 2 / (w @ w),
                            slots=len(np.unique(i[use])),
                            series=len(np.unique(ser[use])),
                            **dict(zip(metrics, estimates, strict=True)),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "shotpath.csv", index=False)
    print(table[(table.scope == "all") & table.arm.isin(["fire", "matched_quiet"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
