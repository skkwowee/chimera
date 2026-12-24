"""Choose the living CT with most travel slack at each scheduled read, before any attempt."""

import numpy as np
from crocoiteeuclaseheddlefield16 import axis, unit
from crocoiteeuclaseheddlemap16 import anchors, data, paths, read, store
from crocoiteeuclaserelayroster16 import labels
from crocoiteeuclasewarpsample16 import relay
from crocoiteeuclasewarpsample16 import store as warp


def main():
    b, d, src, n, f, a, count, route = data()
    ex = read("expand", warp)
    q = read("ray", warp)
    ray = read("ray", relay)

    def cat(x, y):
        return np.concatenate([x, y])

    r = cat(n["r"], ex["r"])
    bomb = cat(n["bomb"], ex["bomb"])
    x = cat(n["x"], ex["x"]).astype(float)
    live = x[:, -1, :, 0] > 0
    delay = cat(f["delay"], labels(ex))
    path = cat(a["route"][:, -1], ex["path"][:, -1])
    kit = cat(a["kit"], ex["kit"])
    age = cat(n["age"], ex["age"])
    remain = 41 - age / 64
    slack = remain[:, None] - np.where(kit, 5, 10) - (path - 60).clip(0) / 230
    slack = np.where(live & (np.arange(10) >= 5), slack, -90)
    row = np.arange(len(r))
    j = slack.argmax(1)
    assert live[row, j].all() and (j >= 5).all()
    off = live[:, 5:] & (np.arange(5, 10) != j[:, None])
    unique, first, rev = np.unique(r, return_index=True, return_inverse=True)
    np.testing.assert_array_equal(bomb[first][rev], bomb)
    points, keep, error = anchors(d, unique, bomb[first])
    print("unique", len(unique), "snap misses", (error >= 180).sum(), flush=True)
    eye = x[:, -1, 5:, 2:5].copy()
    eye[:, :, 2] += 64 - 18 * x[:, -1, 5:, 7]
    # An attacker at a nav point must see the bomb area, not the selected CT's current position.
    line, danger = paths(d, r, points[rev], keep[rev], eye, bomb + [0, 0, 45.0])
    ability = (1 - cat(ray["flash0"], q["flash0"])[:, 5:] / 2).clip(0, 1)
    aim = axis(x[:, -1, 5:])
    old = axis(x[:, 0, 5:])
    ref = unit(bomb[:, None] + [0, 0, 45.0] - eye)
    actual = cat(ray["angle0"], q["angle0"])[:, 5:, :5]
    visible = cat(ray["wall0"], q["wall0"])[:, 5:, :5] & ~cat(ray["smoke0"], q["smoke0"])[:, 5:, :5]
    pos = x[:, -1, :5, 2:5].copy()
    pos[:, :, 2] += 45 - 14 * x[:, -1, :5, 7]
    legal = off[:, :, None] & live[:, None, :5]
    print("reads", len(r), off.any(1).sum(), (delay[row, j] <= 128).sum(), flush=True)
    np.savez(
        store("grid"),
        r=r,
        j=j,
        off=off,
        live=live,
        slack=slack,
        eye=eye,
        ability=ability,
        aim=aim,
        old=old,
        ref=ref,
        line=line,
        danger=danger,
        points=points[rev],
        keep=keep[rev],
        legal=legal,
        visible=visible,
        actual=actual,
        pos=pos,
        path=path,
        delay=delay,
        age=age,
    )


if __name__ == "__main__":
    main()
