"""Compare current and pre-death motion, gaze and demo cues at a common landmark."""

import numpy as np
from crocoiteeuclasebobbindata16 import read, store
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclaselumenfield16 import rotate


def main():
    o = read("data", store)
    t = read("task", store)
    ray = read("ray", store)
    i, j, u, v = [t[k] for k in ["i", "j", "u", "v"]]
    x = o["x"].astype(float)
    live = o["live"]
    alt = rotate(live)
    peer = alt[i, j]
    other = (np.arange(10) // 5 != j[:, None] // 5) & live[i]
    friend = (np.arange(10) // 5 == j[:, None] // 5) & live[i] & (j[:, None] != np.arange(10))
    pos = x[i, -1, j, 2:5]
    bomb = o["bomb"][i]
    dead = x[i, 31, v, 2:5]
    killer = x[i, 64, u, 2:5]

    def dist(z):
        return np.linalg.norm(z, axis=-1)

    def near(z):
        return np.exp(-dist(z) / 600)

    def best(z, mask):
        return (z * mask).max(1)

    def delta(z):
        return np.exp(-z / 650)

    gap = x[i, -1, :, 2:5] - pos[:, None]
    path = o["path"][i, -1]
    reach = delta(path)
    kit = o["kit"][i, j]
    ct = j >= 5
    own = o["count"][i, j // 5]
    opp = o["count"][i, 1 - j // 5]
    slack = 41 - o["age"][i] / 64 - np.where(kit, 5, 10) - (path[np.arange(len(i)), j] - 60).clip(0) / 230
    state = np.c_[
        ct,
        t["ally"],
        j == u,
        own,
        opp,
        o["age"][i] / 2624,
        x[i, -1, j, 0] / 100,
        o["gear"][i, j],
        kit,
        slack.clip(-5, 10) / 10 * ct,
    ]
    space = np.c_[
        state,
        near(bomb - pos),
        delta(o["path"][i, -1, j]),
        t["dist"] < 80,
        near(dead - pos),
        near(killer - pos),
        best(near(gap), friend),
        best(near(gap), other),
        best(reach, friend),
        best(reach, other),
        o["before"][i, v],
    ]
    ref = unit(bomb - pos)
    toward = unit(killer - pos)

    def move(p, end):
        def vector(period):
            z = x[i, end, p, 2:5] - x[i, end - period, p, 2:5]
            return (z / (period * 250 / 64)).clip(-1, 1)

        a = vector(32)
        b = vector(8)

        def dot(z, y):
            return (z * y).sum(1)

        return np.c_[dist(a), dist(b), dot(a, ref), dot(b, ref), dot(a, toward), dot(b, toward), x[i, end, p, 7]]

    def look(p, end, lag):
        eye = pos.copy()
        eye[:, 2] += 64 - 18 * x[i, -1, j, 7]
        target = x[i, -1, :, 2:5].copy()
        target[:, :, 2] += 45 - 14 * x[i, -1, :, 7]
        gaze = axis(x[:, end])[i, p]
        angle = project(gaze[:, None], unit(target - eye[:, None]))
        if end == 64 and np.array_equal(j, p):
            np.testing.assert_allclose(angle[other], ray["angle0"][i, j][other], atol=0.02)
        focus = np.exp(-angle / 15)
        clear = (ray["wall" + lag] & ~ray["smoke" + lag])[i, j]
        ready = (1 - ray["flash" + lag][i, j] / 2).clip(0, 1)
        seen = focus * clear * ready[:, None]
        direct = np.exp(-project(gaze, unit(bomb - eye)) / 25)
        return np.c_[
            direct,
            best(focus, other),
            best(seen, other),
            focus[np.arange(len(i)), u] * t["ally"],
            seen[np.arange(len(i)), u] * t["ally"],
        ]

    clear = ray["wall0"] & ~ray["smoke0"]
    aimed = np.exp(-ray["angle0"] / 15) * (1 - ray["flash0"] / 2).clip(0, 1)[:, :, None]
    danger = np.c_[
        best(clear[i, j], other),
        best(clear[i, :, j] * aimed[i, :, j], other),
        best(aimed[i, :, j], other),
        ray["flash0"][i, j].clip(0, 2) / 2,
    ]
    out = dict(
        space=space,
        motion=move(j, 64),
        prior=move(j, 32),
        wrong=move(peer, 64),
        now=look(j, 64, "0"),
        old=look(j, 32, "0"),
        swap=look(peer, 64, "0"),
        danger=danger,
    )
    bank = np.full(live.shape, -1)
    bank[i, j] = np.arange(len(i))
    for tag, p in [("cue", j), ("other", peer)]:
        out[tag] = np.c_[o["cue"][i, 33:, p].any(1), o["cue"][i, 1:33, p].any(1), t["report"][bank[i, p], 1, :2]]
    out["priorcue"] = t["report"][:, 0]
    out["available"] = friend.any(1)
    print("swapped", sum(j != peer), sum(out["available"]))
    np.savez(store("field"), **out)


if __name__ == "__main__":
    main()
