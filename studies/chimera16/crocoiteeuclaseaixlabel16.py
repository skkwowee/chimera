"""Development-only labels. Freeze the as-of bearing, then measure rotation without translating it."""

import numpy as np
from crocoiteeuclasearlesfit16 import data, path, read, weave
from crocoiteeuclaseheddlefield16 import axis, project, unit
from fuseclock16 import rounds


def store(k):
    return path(k).with_name("crocoiteeuclaseaix" + k + "-local.npz")


def bearings(a):
    i, u, v = a["i"], a["u"], a["v"]
    x = a["x"][:, -1]
    gap = x[i, v, 2:5] - x[i, u, 2:5]
    gap[:, 2] += -19 - 14 * x[i, v, 7] + 18 * x[i, u, 7]
    return unit(gap)


def main():
    _, d, src, *_ = data()
    a = read("data", weave)
    i, u = a["i"], a["u"]
    r = a["r"]
    x = a["x"][:, -1]
    aim = bearings(a)
    initial = project(axis(x)[i, u], aim)
    ticks = np.arange(0, 65, 4)
    future = np.zeros((len(r), len(ticks), 10, 8), "f")
    for rid, start, _, frames, _ in rounds(d):
        h = np.flatnonzero(r == rid)
        offset = a["tick"][h, None] - start + ticks
        assert (offset >= 0).all()
        left, right = np.where(offset < len(frames))
        future[h[left], right] = frames[offset[left, right], :, :8]
    np.testing.assert_allclose(future[:, 0], x[:, :, :8], atol=1e-4)
    values = []
    for h in range(len(ticks)):
        f = future[:, h]
        angle = project(axis(f.astype(float))[i, u], aim)
        values.append(np.where(f[i, u, 0] > 0, angle, 999))
    angles = np.stack(values, 1)
    np.testing.assert_allclose(angles[:, 0], initial, atol=0.001)
    marked = (angles[:, 1:] <= 12) & (angles[:, :-1] <= 12)
    delay = np.where(marked.any(1), ticks[marked.argmax(1)], 9999)
    eligible = initial >= 25
    print("pairs, eligible, turns", len(i), eligible.sum(), sum(eligible & (delay <= 28)))
    print("scheduled", sum(eligible & (i < len(src))), sum(eligible & (delay <= 28) & (i < len(src))))
    np.savez(store("label"), initial=initial, delay=delay, eligible=eligible, alive=future[:, 8, :, 0] > 0)


if __name__ == "__main__":
    main()
