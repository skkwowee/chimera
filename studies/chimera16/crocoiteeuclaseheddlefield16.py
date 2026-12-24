"""Cover of the bomb at first touch. Factor spatial alignment and changes in gaze."""

import numpy as np
from crocoiteeuclaserelaypair16 import axis, project
from crocoiteeuclasevanesector16 import OUT
from crocoiteeuclaseweftrace16 import read
from crocoiteeuclaseweftrace16 import store as weft


def store(k):
    return OUT / ("crocoiteeuclaseheddle" + k + "-local.npz")


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1)


def main():
    o = read("tap", weft)
    q = read("ray", weft)
    p = read("probe", weft)
    ix = p["actual"]
    who = o["j"][ix]
    x = o["x"][ix, :33].astype(float)
    live = x[:, -1, :, 0] > 0
    off = live[:, 5:] & (who[:, None] != np.arange(5, 10))
    legal = off[:, :, None] & live[:, None, :5]
    clear = q["wall0"][ix, 5:, :5] & ~q["smoke0"][ix, 5:, :5] & legal
    ability = (1 - q["flash0"][ix, 5:] / 2).clip(0, 1)

    def eye(t):
        pos = x[:, t, 5:, 2:5].copy()
        pos[:, :, 2] += 64 - 18 * x[:, t, 5:, 7]
        return pos

    def target(t):
        pos = x[:, t, :5, 2:5].copy()
        pos[:, :, 2] += 45 - 14 * x[:, t, :5, 7]
        return pos

    def bearing(t):
        return unit(target(t)[:, None] - eye(t)[:, :, None])

    def gaze(t):
        return axis(x[:, t, 5:])

    def angle(v, b):
        return project(v[:, :, None], b)

    bomb = o["bomb"][ix].astype(float)
    bomb[:, 2] += 45
    aim = gaze(-1)
    now = bearing(-1)
    err = angle(aim, now)
    np.testing.assert_allclose(err[legal], q["angle0"][ix, 5:, :5][legal], atol=0.02)
    ref = unit(bomb[:, None] - eye(-1))
    away = angle(-ref, now)
    dist = np.linalg.norm(target(-1)[:, None] - eye(-1)[:, :, None], axis=3)

    def score(e):
        return np.exp(-e / 15) * ability[:, :, None] * legal

    actual = score(err)

    def peak(v):
        return v.max((1, 2))

    gap = bomb[:, None] - eye(-1)
    sep = np.linalg.norm(gap, axis=-1)
    space = np.c_[
        peak(np.exp(-dist / 500) * legal),
        peak(score(away)),
        peak(score(180 - away)),
        (np.exp(-sep / 400) * off).max(1),
        off.sum(1),
    ]
    history = np.stack([score(angle(gaze(t), bearing(t))) for t in range(0, 33, 4)], axis=1)
    stable = np.stack([score(angle(gaze(t), now)) for t in range(0, 33, 4)], axis=1)
    fields = dict(
        actual=actual,
        open=actual * clear,
        hidden=actual * ~clear,
        away=score(away),
        back=score(angle(-aim, now)),
        hover=history.mean(1),
        held=history.min(1),
        fixed=stable.mean(1),
        early=history[:, :4].mean(1),
        old=history[:, 0],
        mid=history[:, 4],
        oldaim=stable[:, 0],
        oldpos=score(angle(aim, bearing(0))),
        turn=(actual - stable[:, 0]).clip(0),
        move=(actual - score(angle(aim, bearing(0)))).clip(0),
    )
    out = {k: peak(v) for k, v in fields.items()}
    out.update(
        ix=ix,
        space=space,
        off=off,
        clear=clear,
        legal=legal,
        err=err,
        ability=ability,
        history=history,
        stable=stable,
        eye=eye(-1),
        aim=aim,
        ref=ref,
        dist=dist,
    )
    print(len(ix), off.any(1).sum(), (peak(actual) > 0.35).sum(), (peak(actual * ~clear) > 0.35).sum())
    np.savez(store("field"), **out)


if __name__ == "__main__":
    main()
