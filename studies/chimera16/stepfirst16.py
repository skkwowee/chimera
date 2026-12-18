"""Which party fires and deals damage first after an unseen enemy step?

Compare against a different live enemy of the same listener at the
same cutoff. Firing order is not targeting. Damage includes utility.
Future first shots and damage are descriptive labels only.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def links(n):
    state = np.load(OUT.parent / "chimera12/history.npy", mmap_mode="r")[:n, -5:]
    live = state[:, -1, :, 5] > 0
    pulse = np.load(OUT / "pulsefeatures-local.npz")["core"][:n, :, :3]
    r, e = np.where(pulse[..., 2] > 0)
    i = e // 5
    j = (1 - i // 5) * 5 + e % 5
    assert (live[r, i] & live[r, j]).all()
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:n].any(1)
    view = np.load(OUT / "pastview-local.npz")["possible"][:n, -5:].any(1)
    rays = np.load(OUT / "sight-local.npy", mmap_mode="r")[:n, -1].any(-1)
    damage = np.load(OUT.parent / "chimera15/contact_local.npy", mmap_mode="r")[:n, -4:].any(1)
    quiet = live & ~fire
    valid = quiet[r] & quiet[r, i, None] & ~view[r, i] & ~rays[r, i] & ~damage[r, i] & ~damage[r, :, i]
    valid &= np.arange(10) // 5 != i[:, None] // 5
    u = np.arange(len(r))
    use = valid[u, j]
    r, i, j, valid = [x[use] for x in (r, i, j, valid)]
    u = np.arange(len(r))
    step = np.load(OUT / "demosound-local.npz")["events"][:n, -4:, :, 1, 0].any(1)
    valid &= ~step[r]
    valid[u, j] = False
    x = state[r, -1]
    diff = x[:, :, :3] - x[u, i, None, :3]
    dist = np.linalg.norm(diff, axis=2)
    err = abs((np.rad2deg(np.arctan2(diff[:, :, 1], diff[:, :, 0])) - x[u, i, None, 3] + 180) % 360 - 180)
    speed = np.linalg.norm(x[:, :, :2] - state[r, -3, :, :2], axis=2)
    ready = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1]
    loaded = (ready[..., 0] >= 4) & (ready[..., 1] > 0) & (ready[..., 2] == 0)

    def gap(a):
        return abs(a - a[u, j, None])

    distance = gap(np.log(dist.clip(min=1)))
    aim = gap(err)
    movement = gap(speed)
    for name, mask in dict(
        range_only=distance <= np.log(1.5),
        aim=(distance <= np.log(1.5)) & (aim <= 30),
        motion=(distance <= np.log(1.5)) & (aim <= 30) & (movement <= 75) & (loaded == loaded[u, j, None]),
        tight=(gap(dist) <= 100) & (aim <= 30) & (movement <= 75) & (loaded == loaded[u, j, None]),
    ).items():
        cand = valid & mask
        cost = distance / np.log(1.5) + aim / 30 + movement / 150
        b = np.where(cand, cost, np.inf).argmin(1)
        for key, sel in [("eligible", u >= 0), (name, cand.any(1))]:
            if key == "eligible" and name != "range_only":
                continue
            for role, a in [("emitter", j), ("alternative", b)]:
                if role == "alternative" and key == "eligible":
                    continue
                yield key, role, r[sel], i[sel], a[sel], dist[u, a][sel], err[u, a][sel], speed[u, a][sel]


def main():
    d = pd.read_csv(OUT.parent / "chimera12/rows.csv")
    n = len(d)
    shots = np.load(OUT / "nextfire-local.npy")[:n]
    shots = np.where(shots > 0, shots, 999)
    hurt = np.load(OUT / "outcomes-local.npz")["damage"][:n]
    hurt = np.where(hurt > 0, hurt, 999)
    rows = []
    for name, role, r, i, j, dist, angle, speed in links(n):
        a, b = shots[r, i], shots[r, j]
        c, e = hurt[r, i, j], hurt[r, j, i]
        for seconds in [1, 3]:
            end = seconds * 64
            first = (a < b) & (a <= end)
            hitfirst = (c < e) & (c <= end)
            both = first & hitfirst & (c >= a)
            rows.append(
                dict(
                    sample=name,
                    role=role,
                    seconds=seconds,
                    links=len(r),
                    windows=len(np.unique(r)),
                    listeners=len(np.unique(r * 10 + i)),
                    distance=dist.mean(),
                    angle=angle.mean(),
                    speed=speed.mean(),
                    listener_shot=(a <= end).sum(),
                    listener_first=first.sum(),
                    enemy_first=((b < a) & (b <= end)).sum(),
                    simultaneous=((a == b) & (a <= end)).sum(),
                    listener_hits=(c <= end).sum(),
                    listener_hit_first=hitfirst.sum(),
                    enemy_hit_first=((e < c) & (e <= end)).sum(),
                    first_both=both.sum(),
                    hit_before_enemy_fire=(both & (c < b)).sum(),
                    first_shot_tick_hit=(both & (c == a)).sum(),
                    first_rate=first.mean(),
                    both_rate=both.mean(),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "stepfirst.csv", index=False)
    print(table[table.seconds == 3].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
