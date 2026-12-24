"""Quiet off-angle players, with and without preceding enemy movement reports."""

import numpy as np
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasequiverally16 import next_damage
from crocoiteeuclaserelayweight16 import panel, store


def axis(x):
    yaw, pitch = np.deg2rad(x[..., 5:7]).transpose(2, 0, 1)
    return np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)


def project(a, b):
    return np.rad2deg(np.arccos((a * b).sum(-1).clip(-1, 1)))


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(store("grid")) as f, np.load(store("ray")) as r:
        n = dict(f)
        x = n["x"].astype(float)
        live = x[:, -1, :, 0] > 0
        fire = n["cue"][:, :, :, 0].any(1)
        step = n["cue"][:, :, :, 1].any(1)
        actor = np.arange(10)
        off = actor[:, None] // 5 != actor // 5
        gap = x[:, -1, None, :, 2:5] - x[:, -1, :, None, 2:5]
        dist = np.linalg.norm(gap, axis=-1)
        elig = (
            (live & ~fire)[:, :, None]
            & live[:, None, :]
            & off
            & (dist <= 1500)
            & (r["angle0"] >= 15)
            & (r["angle0"] <= 140)
        )
        for lag in (8, 16, 32):
            elig &= r["angle" + str(lag)] >= 10
        i, j, h = np.where(elig)
        row = i[:, None]
        alt = rotate(live)
        other = alt[i, h]
        a = x[i, :, j]
        t = x[i, :, h]
        forward = axis(a)
        delta = t[:, -1, 2:5] - a[:, -1, 2:5]
        delta[:, 2] += 45 - 14 * t[:, -1, 7] - 64 + 18 * a[:, -1, 7]
        bearing = delta / np.linalg.norm(delta, axis=1).clip(1)[:, None]
        angle = r["angle0"][i, j, h]
        np.testing.assert_allclose(project(forward[:, -1], bearing), angle, atol=0.01)
        recent = project(forward[:, -2], forward[:, -1])
        future = n["future"][i, :, j].astype(float)
        valid = future[:, :, 0] > 0
        # Frozen world bearing prevents the opponent's movement counting as a turn.
        error = project(axis(future), bearing[:, None])
        moved = project(axis(future), forward[:, -1, None])
        align = valid & (error <= 10) & (moved >= 10)
        turn = valid & (error <= angle[:, None] - 10)

        def when(mask):
            return np.where(mask.any(1), (mask.argmax(1) + 1) * 8, 9999)

        hit = next_damage(n, i, j, h)
        reverse = next_damage(n, i, h, j)

        def seen(lag):
            return r["wall" + str(lag)] & ~r["smoke" + str(lag)]

        clear = seen(0)
        hidden = ~(clear[i, j, h] | seen(32)[i, j, h])
        friends = live[i] & (actor // 5 == j[:, None] // 5) & (actor != j[:, None])
        visible = clear[row, actor, h[:, None]]
        focus = np.exp(-r["angle0"][row, actor, h[:, None]] / 12)
        watched = visible & friends
        active = watched & (focus > np.exp(-1))
        pos = x[:, -1, :, 2:5]
        prox = np.linalg.norm(pos[i] - pos[i, j, None], axis=2)

        def summary(v):
            return (v * friends).max(1)

        block = np.c_[
            friends.sum(1),
            summary(np.exp(-prox / 800)),
            summary(visible),
            summary(focus * visible),
            summary(fire[i] * visible),
            summary(step[i] * visible),
        ]

        def kin(p):
            move = p[:, -1, 2:5] - p[:, -3, 2:5]
            return np.c_[np.linalg.norm(move, axis=1) / 60, p[:, -1, 7], move[:, 2] / 60]

        distance = dist[i, j, h]
        sitegap = np.linalg.norm(pos - n["bomb"][:, None], axis=2)
        basic = np.c_[
            j < 5,
            n["age"][i] / 1280,
            angle / 90,
            np.exp(-angle / 20),
            distance / 1000,
            np.exp(-distance / 500),
            hidden,
            clear[i, j, h],
            seen(32)[i, j, h],
            r["smoke0"][i, j, h],
            r["flash0"][i, j],
            sitegap[i, j] / 1500,
            sitegap[i, h] / 1500,
            a[:, -1, 0] / 100,
            t[:, -1, 0] / 100,
        ]
        motion = np.c_[
            kin(a),
            kin(t),
            recent.clip(0, 40) / 40,
            project(forward[:, 1], forward[:, -1]).clip(0, 60) / 60,
            (project(forward[:, -2], bearing) - angle).clip(-30, 30) / 30,
            (project(forward[:, 1], bearing) - angle).clip(-60, 60) / 60,
            r["angle0"][i, h, j] / 90,
        ]

        def reports(src):
            v = n["cue"][i, :, src, :].reshape(len(i), 2, 16, 2).any(2).reshape(len(i), 4)
            return np.c_[v, v * np.exp(-distance[:, None] / 850), v * (distance[:, None] <= 1100)]

        own = n["cue"][i, :, j, 1].reshape(len(i), 2, 16).any(2)
        opponents = live[i] & (actor // 5 != j[:, None] // 5)
        totals = np.c_[(opponents * fire[i]).sum(1), (opponents * step[i]).sum(1), own]
        missing = np.isin(
            d.demo.to_numpy()[n["r"][i]], ["the-mongolz-vs-aurora-m1-dust2", "mouz-vs-the-mongolz-m1-ancient"]
        )
        print(
            len(i),
            len(np.unique(n["r"][i])),
            hidden.sum(),
            missing.sum(),
            (when(align) <= 64).sum(),
            (hit <= 128).sum(),
        )
        np.savez(
            store("pair"),
            i=i,
            j=j,
            h=h,
            hidden=hidden,
            missing=missing,
            dist=distance,
            held=recent <= 3,
            step=step[i, h],
            fire=fire[i, h],
            multi=other != h,
            covered=active.any(1),
            align=when(align),
            turn=when(turn),
            hit=hit,
            reverse=reverse,
            basic=basic,
            motion=motion,
            block=block,
            totals=totals,
            sound=reports(h),
            wrong=reports(other),
        )


if __name__ == "__main__":
    main()
