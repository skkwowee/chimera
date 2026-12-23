"""Freeze eye position, target and heading separately for spectator scoring."""

import numpy as np
from crocoiteeuclasereedturn16 import angles, rotate
from crocoiteeuclasevergememory16 import follow
from crocoiteeuclasevergenet16 import OUT, load, local
from crocoiteeuclasevergenet16 import store as prev


def store(key):
    return OUT / ("crocoiteeuclasewake" + key + "-local.npz")


def main():
    b, z, _, _ = load()
    s = b["s"]
    live = b["alive"]
    rot = rotate(live)
    row = np.arange(len(s))[:, None]
    i = np.arange(10)
    enemy = live[:, :, None] & live[:, None, :] & (i[:, None] // 5 != i // 5)

    with np.load(local("data")) as f:
        bank = dict(f)
    out = {}

    def pose(t):
        n = np.searchsorted(z["off"], t)
        assert z["hs"][n - 1] == z["off"][n] == t
        x = z["x"][s, n]
        vis = z["view"][s, n - 1] & enemy
        # Require a rough field of view for the historical visual cue.
        return x, vis, vis & (angles(x, x[:, :, 3:5]) > np.exp(-52 / 22))

    for h in (0, 16, 32):
        before, _, v0 = pose(h - 16)
        mid, _, v1 = pose(h - 8)
        end, clear, _ = pose(h)
        active = enemy & ~clear
        valid = (mid[:, :, 5] > 0) & (before[:, :, 5] > 0)
        active &= valid[:, :, None] & valid[:, None, :]
        scale = 1 - (bank[str(h) + "_remain"] / 2).clip(0, 1)

        heading = end[:, :, 3:5]
        np.testing.assert_allclose(follow(end, end, heading), angles(end, heading), atol=1e-6)

        dist = np.linalg.norm(before[:, :, None, :3] - before[:, None, :, :3], axis=3)
        near = np.exp(-dist / 850) * active
        k = str(h) + "_"

        def pool(w):
            return np.stack([w.max(2), w.max(1)], 2)

        def both(w, scale=scale):
            return pool(w * scale[:, :, None])

        out[k + "range"] = pool(near)
        traj = {}
        for j in range(8):
            x = end if j & 4 else before
            y = end if j & 2 else before
            direction = (end if j & 1 else before)[:, :, 3:5]
            v = follow(x, y, direction)
            traj[j] = v
            out[k + "f" + str(j)] = both(near * v)
        cur = traj[7]
        out[k + "flat"] = both(active * cur)
        out[k + "both"] = both(near * cur * cur.transpose(0, 2, 1) * scale[:, None, :])
        out[k + "still"] = both(near * np.minimum(cur, traj[0]))
        for tag, bit in (("turn", 1), ("target", 2), ("self", 4)):
            delta = cur - traj[7 - bit]
            out[k + tag] = both(near * delta.clip(0))
            out[k + tag + "rev"] = both(near * (-delta).clip(0))
        with np.load(prev("memory")) as f:
            np.testing.assert_allclose(
                np.dstack([out[k + t] for t in ("range", "f7", "turn")]), f[k + "current"][:, :, :6], atol=1e-6
            )
        out[k + "rotate"] = both(near * follow(end, end, end[row, rot, 3:5]))
        future = end.copy()
        future[:, :, :3] += end[:, :, :3] - before[:, :, :3]
        for tag, x, y in (("lead", end, future), ("advance", future, end), ("drift", future, future)):
            out[k + tag] = both(near * follow(x, y, end[:, :, 3:5]))
        out[k + "pair"] = near * cur * scale[:, :, None]
        out[k + "active"] = active
        print(h, active.sum())
    np.savez(store("data"), **out)


if __name__ == "__main__":
    main()
