"""Development-only new firearm discharge pairs, using history through cutoff.

Both teammates were silent at lags 32..63 and fired in 0..31. Require at
least three alive on their team at lag 32. One unordered pair per window.
Nearest means either player was the other's closest live teammate before
the interval. Infer direction from each latest matched bullet record and
nearest angular opposing torso at the preceding 8Hz frame (<=5 degrees).
Also compare actual latest firearm HP victims in the interval, independent
of bullet coverage. Different latest victims cannot rule out shared earlier
hits. Matched non-nearest pairs come from other rounds. No intent inferred.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    x = h[:, -2]
    live = x[:, :, 5] > 0
    slots = np.arange(10)
    team = slots[:, None] // 5 == slots // 5
    ally = live[:, None, :] & team & ~np.eye(10, dtype=bool)
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    nearest = np.where(ally, dist, np.inf).argmin(2)
    with np.load(OUT / "fireclock-local.npz") as z:
        fire = z["counts"] > 0
        age = z["age"]
    start = live & ~fire[:, 2] & fire[:, 3] & (ally.sum(2) >= 2)
    r, i, j = np.where(start[:, :, None] & start[:, None, :] & np.triu(team, 1))
    close = (nearest[r, i] == j) | (nearest[r, j] == i)
    rival = (slots // 5 != i[:, None] // 5) & live[r]
    assert rival.any(1).all()
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    bullet = np.load(OUT / "bulletpose-local.npy", mmap_mode="r")
    hit = np.load(OUT / "spraypast-local.npy", mmap_mode="r")

    def target(slot):
        shot = bullet[r, slot]
        lag = age[r, slot]
        assert ((lag >= 0) & (lag < 32)).all()
        valid = shot[:, 0] == lag + 1
        pos = pose[r, 15 - lag // 8]
        delta = pos[:, :, :3] - shot[:, None, 1:4]
        delta[:, :, 2] += 45
        pitch, yaw = np.deg2rad(shot[:, 4:6]).T
        axis = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 1)
        cosine = (delta * axis[:, None]).sum(2) / np.linalg.norm(delta, axis=2).clip(min=1)
        err = np.where(rival & (pos[:, :, 5] > 0), np.degrees(np.arccos(cosine.clip(-1, 1))), 999)
        aimed = valid & (err.min(1) <= 5)
        hp = hit[r, slot]
        victim = np.where((hp[:, 0] > 0) & (hp[:, 0] <= 32), hp[:, 1], -1)
        return valid, aimed, err.argmin(1), victim

    va, aa, a, ha = target(i)
    vb, ab, b, hb = target(j)
    spacing = dist[r, i, j]
    ranges = np.sort(np.stack([np.where(rival, dist[r, k], np.inf).min(1) for k in (i, j)], 1), axis=1)
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    split = r < n
    l, q = np.where(
        close[:, None]
        & ~close[None, :]
        & (split[:, None] == split)
        & (rounds[:, None] != rounds)
        & (i[:, None] // 5 == i // 5)
        & (rival.sum(1)[:, None] == rival.sum(1))
    )
    cost = np.column_stack([abs(spacing[l] - spacing[q]) / 200, abs(ranges[l] - ranges[q]) / 300])
    matched = np.zeros(len(r), bool)
    for k in np.argsort((cost**2).sum(1)):
        if cost[k].max() <= 1 and not (matched[l[k]] or matched[q[k]]):
            matched[l[k]] = matched[q[k]] = True
    rows = []
    for mode, use in [("all", r >= 0), ("multiple_enemies", rival.sum(1) >= 2), ("matched", matched)]:
        for name, base in [("pooled", r >= 0), ("scored", split), ("extra", ~split)]:
            for kind, mask in [("nearest", close), ("other", ~close)]:
                g = use & base & mask
                if not g.any():
                    continue
                aimed = g & aa & ab
                both = g & (ha >= 0) & (hb >= 0)
                rows.append(
                    dict(
                        mode=mode,
                        split=name,
                        partner=kind,
                        pairs=g.sum(),
                        windows=np.unique(r[g]).size,
                        spacing=spacing[g].mean(),
                        coverage=(g & va & vb).sum(),
                        both_aim=aimed.sum(),
                        same_aim=(aimed & (a == b)).sum(),
                        different_aim=(aimed & (a != b)).sum(),
                        both_hit=both.sum(),
                        aimed_and_hit=(aimed & both).sum(),
                        both_consistent=(aimed & both & (a == ha) & (b == hb)).sum(),
                        same_hit=(both & (ha == hb)).sum(),
                        different_hit=(both & (ha != hb)).sum(),
                        shared_prior_nearest=(
                            g
                            & (
                                np.where(rival, dist[r, i], np.inf).argmin(1)
                                == np.where(rival, dist[r, j], np.inf).argmin(1)
                            )
                        ).sum(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cofiretarget.csv", index=False, float_format="%.5f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
