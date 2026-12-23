"""Turn toward an earlier position following a demo cue."""

import numpy as np
from crocoiteeuclasecuesight16 import aligned
from crocoiteeuclaseexitgrid16 import events
from crocoiteeuclasefirenet16 import GRID, ROOT, sample
from crocoiteeuclaseray16 import degrees, grid
from crocoitephenakiteroll16 import RAY

FILE = ROOT / "crocoiteeuclasefiremotion-local.npz"


def main():
    z = sample()
    s, q, j, path = grid(z)
    count = events(z)
    with np.load(GRID) as a, np.load(RAY) as c:
        t, u, v = a["t"], a["u"], a["v"]
        live = a["live"]
        ix, h = np.where(live)
        rows = t[ix]
        np.testing.assert_array_equal(c["s"], s)
        np.testing.assert_array_equal(j[t], a["j"])
        np.testing.assert_array_equal(q[t], a["q"])
        lines = aligned(z, s, c)
        line = lines[q[:, None], 4 * j[:, None] + np.arange(5)]
        np.testing.assert_array_equal(a["x"][ix, h, 17], line[rows, -1, u[ix], v[ix, h]])
    np.testing.assert_array_equal(z["off"][4:], np.arange(5) * 8)
    clock = (
        (100 * z["r"][s[q], None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s[q], None] + 32 * (1 + j[:, None])
    )
    old = path[:, 2]
    now = path[:, 4]

    def speed(i, k):
        return np.linalg.norm(path[:, k, :, :2] - path[:, i, :, :2], axis=2) / (32 * (k - i))

    early = speed(0, 2)
    recent = speed(2, 4)
    final = speed(3, 4)
    gaze = degrees(now)
    prior = degrees(old)
    fixed = old.copy()
    fixed[:, :, 3:5] = now[:, :, 3:5]
    turned = degrees(fixed)

    def sight(p, g, t):
        return line[:, t] & (g <= 45) & (p[:, :, 14, None] <= 0)

    past = sight(old, prior, 2)
    present = sight(now, gaze, 4)
    shot = count("shot", -32, -16, clock) > 0
    step = count("step", -32, -16, clock) > 0
    damage = count("take", -32, -16, clock) > 0
    out = {}
    for name, i, k in (("own", u[ix], v[ix, h]), ("rival", v[ix, h], u[ix])):
        p = rows, i, k
        gap = np.linalg.norm(old[rows, i, :3] - old[rows, k, :3], axis=1)
        before = past[p]
        after = present[p]
        aim = (prior[p] - turned[p]).clip(-30, 30) / 30
        align = np.exp(-turned[p] / 12) - np.exp(-prior[p] / 12)
        decel = (early[rows, i] - recent[rows, i]).clip(-1, 1)
        slow = (1 - final[rows, i]).clip(-1, 1)
        cols = [
            aim,
            align,
            decel,
            slow,
            before,
            after & ~before,
            before & ~after,
            shot[rows, k],
            step[rows, k] & (gap <= 1200),
            damage[rows, i],
            old[rows, i, 14] > 0,
        ]
        data = np.zeros((*live.shape, len(cols)), "f")
        data[ix, h] = np.column_stack(cols)
        out[name] = data
        print(name, data.sum((0, 1)))
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
