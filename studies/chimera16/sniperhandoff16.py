"""Rifle teammate sight before and after a shooter's latest discharge.

One inferred opponent by nearest pre-shot body angle within five degrees.
Pair with an alternate live enemy in the same shot. Include later shooter
deaths. Estimated visibility at half-second boundaries, never listener receipts.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development


def links(d, h):
    g = np.load(OUT / "bulletpose-local.npy")
    age = g[..., 0].astype(int) - 1
    awp = np.load(OUT / "awpclock-local.npz")["age"]
    gun = np.load(OUT / "fireclock-local.npz")["age"]
    rifle = np.isin(g[..., 11], [7, 16, 60])
    sniper = (age == awp) & (g[..., 11] == 9)
    r, i = np.where((age >= 32) & (age % 32 > 0) & (age == gun) & (sniper | rifle))
    a = age[r, i]
    t = 7 - a // 32
    assert ((32 * (8 - t) > a) & (32 * (7 - t) < a) & (t + 2 <= 8)).all()
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, 15 - a // 8]
    pre = h[r, t + 8]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, t + 8]
    slots = np.arange(10)
    enemy = slots // 5 != i[:, None] // 5
    valid = enemy & (pose[:, :, 5] > 0) & (pre[:, :, 5] > 0)
    ally = (~enemy) & (slots != i[:, None]) & (pre[:, :, 5] > 0) & inv[:, :, 7:10].any(2)
    delta = pose[:, :, :3] - g[r, i, None, 1:4]
    delta[:, :, 2] += 45
    pitch, yaw = np.deg2rad(g[r, i, 4:6]).T
    direction = np.c_[np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)]
    dist = np.linalg.norm(delta, axis=2)
    theta = np.degrees(np.arccos(((delta * direction[:, None]).sum(2) / dist.clip(min=1)).clip(-1, 1)))
    best = np.where(valid, theta, np.inf).argmin(1)
    row = np.arange(len(r))
    keep = (theta[row, best] <= 5) & (valid.sum(1) >= 2) & ally.any(1)
    mate = np.linalg.norm(pose[:, :, None, :3] - pre[:, None, :, :3], axis=3)
    closest = np.where(ally[:, None, :], mate, np.inf).min(2)
    closest[~ally.any(1)] = 0
    gap = abs(dist - dist[row, best, None]) + abs(closest - closest[row, best, None])
    other = np.where(valid & (slots != best[:, None]), gap, np.inf).argmin(1)
    view = np.load(OUT / "pastview-local.npz")["possible"]
    result = []
    for label, j in [("same", best), ("other", other)]:

        def covered(dt, j=j):
            return (view[r, t + dt, :, j] & ally).any(1)

        old, before, after, later = [covered(k) for k in (-1, 0, 1, 2)]
        alive = h[r, t + 9, j, 5] > 0
        result.append(
            pd.DataFrame(
                dict(
                    weapon=np.where(sniper[r, i], "awp", "rifle"),
                    target=label,
                    series=d.series.to_numpy()[r],
                    rnd=d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r],
                    gap=gap[row, other],
                    dead=h[r, -1, i, 5] <= 0,
                    alive=alive,
                    shooter_view=view[r, t, i, j],
                    prior=old,
                    before=before,
                    after=after,
                    later=later,
                    enter=~before & after,
                    lead=~old & before,
                    handoff=view[r, t, i, j] & ~before & after & ~view[r, t + 1, i, j],
                    gain=after.astype(int) - before.astype(int),
                    accel=after.astype(int) - 2 * before.astype(int) + old,
                )
            )[keep].reset_index(drop=True)
        )
    return result


def main():
    d, h, _, _ = development()
    same, other = links(d, h)
    rows = []
    for name, mask in [
        ("all", same.gap >= 0),
        ("near", same.gap <= 500),
        ("survivors", same.alive & other.alive),
        ("uncovered", ~same.before & ~other.before),
        ("pre_seen", same.shooter_view),
    ]:
        for frame in (same, other):
            for (weapon, target), f in frame[mask].groupby(["weapon", "target"]):
                rows.append(
                    dict(
                        group=name,
                        weapon=weapon,
                        target=target,
                        events=len(f),
                        rounds=f.rnd.nunique(),
                        series=f.series.nunique(),
                        dead_shooters=f.dead.sum(),
                        **f.loc[:, "alive":].mean().to_dict(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "sniperhandoff.csv", index=False)


if __name__ == "__main__":
    main()
