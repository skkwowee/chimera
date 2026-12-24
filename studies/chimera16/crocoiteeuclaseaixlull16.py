"""Within-round matched stationary opponents at shot and earlier quiet ticks. Development only."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixburst16 import OUT, axis, compare, data, fit, folds, geometry, rounds, unit


def sample(d, n):
    index = dict(zip(n["r"], range(len(n["r"])), strict=True))
    records = []
    for r, _start, _, x, e in rounds(d):
        if r not in index:
            continue
        gun = e[:, :, 4]
        for t in np.flatnonzero(gun.sum(1) == 1):
            if t < 96 or gun[t - 32 : t].any():
                continue
            v = gun[t].argmax()
            live = x[t, :, 0] > 0
            if not live[v]:
                continue
            for u in np.flatnonzero(live & (np.arange(10) // 5 != v // 5)):

                def settled(q, x=x, u=u):
                    return np.linalg.norm(x[q, u, 2:5] - x[q - 16, u, 2:5]) <= 5

                if not settled(t):
                    continue
                earlier = [
                    q
                    for q in range(t - 64, max(t - 257, 31), -8)
                    if settled(q) and not gun[q - 32 : q + 1].any() and np.array_equal(x[q, :, 0] > 0, live)
                ]
                if not earlier:
                    continue
                for q in (earlier[0], t):
                    times = q + np.array([-16, 0, 16, 32, 64])
                    frames = np.zeros((5, 10, 8), "f")
                    frames[times < len(x)] = x[times[times < len(x)], :, :8]
                    records.append((index[r], q, u, v, frames, e[q - 32 : q, :, 6].any(0)))
    return map(np.array, zip(*records, strict=True))


def main():
    b, d, src, n, _ = data()
    i, t, u, v, x, steps = sample(d, n)
    r = n["r"][i]
    j = np.arange(len(i))
    shot = j % 2 == 1
    assert np.all(t[shot] - t[~shot] >= 64)
    f = x[:, 1]
    pos = f[j, u, 2:5]
    gap = f[j, v, 2:5] - pos
    direction = unit(gap)
    wall = geometry(d, r, f, u, v)
    gaze = axis(f)

    def dot(z):
        return (z * direction).sum(1)

    count = (f[:, :, 0] > 0).reshape(-1, 2, 5).sum(2)
    delta = pos - x[j, 0, u, 2:5]
    base = np.c_[
        t / 640,
        count,
        u // 5,
        np.log1p(np.linalg.norm(gap, axis=1)),
        wall,
        dot(gaze[j, u]),
        -dot(gaze[j, v]),
        steps[j, u],
        steps[j, v],
        dot(delta),
        np.linalg.norm(delta, axis=1),
    ]
    models = dict(state=base, gun=np.c_[base, shot], context=np.c_[base, shot, shot * wall, shot * dot(gaze[j, u])])
    print("pairs rounds", shot.sum(), len(np.unique(r)))
    rows = []
    for h, tick in [(3, 32), (4, 64)]:
        valid = x[j, h, u, 0] > 0
        disp = x[j, h, u, 2:5] - pos
        alive = x[j, 2 : h + 1, u, 0] > 0
        shift = np.linalg.norm(x[j, 2 : h + 1, u, 2:5] - pos[:, None], axis=2)
        initiated = (alive & (shift >= 20)).any(1)
        future = x[:, h].copy()
        future[future[:, :, 0] <= 0] = f[future[:, :, 0] <= 0]
        moving = geometry(d, r, future, u, v) & valid & (x[j, h, v, 0] > 0)
        future[j, v] = f[j, v]
        frozen = geometry(d, r, future, u, v) & valid
        print(
            "unobserved alive, frozen, moving",
            sum(shot & ~valid),
            sum(~shot & ~valid),
            sum(shot & frozen),
            sum(shot & moving),
        )
        targets = dict(
            start=initiated,
            move=valid & (np.linalg.norm(disp, axis=1) >= 40),
            advance=valid & (dot(disp) >= 40),
            withdraw=valid & (dot(disp) <= -40),
        )
        print(tick, [(name, y[shot].sum(), y[~shot].sum()) for name, y in targets.items()])
        for k, tr, te in folds(b, src):
            assert not tr[te[i], i].any()
            w = tr[:, i].astype("f") / np.bincount(r)[r].astype("f")
            vals = {
                name: np.stack([(fit(design, y, w, te[i]) - y) ** 2 for y in targets.values()], 1)
                for name, design in models.items()
            }
            for scope, take in dict(all=i >= 0, shot=shot, blocked=~wall & ~wall[j ^ 1]).items():
                compare(
                    rows,
                    d,
                    r,
                    take,
                    0,
                    str(tick) + scope,
                    k[:-1],
                    vals,
                    [("gun", "state"), ("context", "gun")],
                    list(targets),
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixlull.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
