"""Direction-specific pair histories, survivor support and negative controls."""

import numpy as np
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclaseweavedata16 import heddle, read, store


def main():
    h = read("data", store)
    g = read("grid", heddle)
    i, u, v = [h[k] for k in ["i", "u", "v"]]
    x = h["x"]
    live = g["live"]
    alt = rotate(live)
    friends = live[i] & (np.arange(10) // 5 == v[:, None] // 5) & (np.arange(10) != v[:, None])
    count = live.reshape(-1, 2, 5).sum(2)

    def location(t):
        feet = x[:, t, :, 2:5]
        eye = feet.copy()
        eye[:, :, 2] += 64 - 18 * x[:, t, :, 7]
        target = feet.copy()
        target[:, :, 2] += 45 - 14 * x[:, t, :, 7]
        return target[:, None] - eye[:, :, None]

    gap = location(-1)
    dist = np.linalg.norm(gap, axis=3)
    near = np.exp(-dist / 640)

    def aim(t, z):
        return project(axis(x[:, t])[:, :, None], unit(z))

    current = aim(-1, gap)
    np.testing.assert_allclose(current[i, u, v], h["angle0"][i, u, v], atol=0.02)

    def rays(err, lag="0"):
        clear = h["wall" + lag] & ~h["smoke" + lag]
        focus = np.exp(-err / 15) * (1 - h["flash" + lag][:, :, None] / 2).clip(0, 1)
        return focus, focus * clear, clear

    now = rays(current)
    old = rays(h["angle32"], "32")
    fixed = rays(aim(0, gap))
    moved = rays(aim(-1, location(0)))
    swapped = rays(project(axis(x[:, -1])[np.arange(len(x))[:, None], alt][:, :, None], unit(gap)))

    def pair(z):
        return np.c_[z[i, u, v], z[i, v, u]]

    def encode(rr):
        f, a, c = rr
        return np.c_[pair(f), pair(a), pair(c), f[i, u, v] * f[i, v, u], a[i, u, v] * a[i, v, u]]

    def support(rr):
        f, a, c = rr

        def top(z):
            return (z * friends).max(1)

        return np.c_[
            top(f[i, :, u]),
            top(a[i, :, u]),
            top(c[i, :, u]),
            top(near[i, :, u]),
            top(near[i, :, v]),
            top(f[i, u]),
            top(a[i, u]),
        ]

    def sound(p, q):
        z = h["cues"]
        return np.c_[z[i, :16, p].any(1), z[i, :16, q].any(1), z[i, 16:, p].any(1), z[i, 16:, q].any(1)]

    def actor(p):
        return np.c_[
            x[i, -1, p, 0] / 100, h["gear"][i, p], h["kit"][i, p], np.exp(-g["path"][i, p] / 800), g["j"][i] == p
        ]

    state = np.c_[u < 5, count[i, u // 5], count[i, v // 5], g["age"][i] / 2624, near[i, u, v], actor(u), actor(v)]
    yes = (h["actor"][i] == u) & (h["victim"][i] == v)
    np.testing.assert_array_equal(np.bincount(i, weights=yes), h["yes"])
    assert np.all(friends[yes].any(1)[h["reply"][i[yes]] <= 128])
    print("eligible", len(i), friends.any(1).sum(), yes.sum(), np.max(state, axis=0))
    np.savez(
        store("features"),
        state=state,
        now=encode(now),
        old=encode(old),
        fixed=encode(fixed),
        moved=encode(moved),
        wrong=encode(swapped),
        help=support(now),
        before=support(old),
        fake=support(swapped),
        sound=sound(u, v),
        other=sound(alt[i, u], alt[i, v]),
        yes=yes,
        allow=friends.any(1),
    )


if __name__ == "__main__":
    main()
