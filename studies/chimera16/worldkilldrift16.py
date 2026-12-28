"""Did observed exposure changes follow pre-kill movement? Development only."""

from functools import partial

import numpy as np
from gapcorner16 import paths
from worldkillwithdraw16 import elapsed, main, rays, select, trigger, wrap


def prepare(d, mid, log, old, new, delay, r, q, tick, *args, past):
    frame, age = elapsed(d, r, tick)
    offsets = np.full((len(q), 10, 5, 3, 3), np.nan, dtype=old.dtype)
    e, src, dst, options = paths(frame, old, past, offsets=offsets)
    assert np.isfinite(offsets).all()
    idx = np.full((len(q), 10, 10), -1)
    idx[e, src, dst] = np.arange(len(e))
    # Compare observed displacement to a stationary baseline and three projections.
    live = old[:, :, 5] > 0
    length = lambda x: np.linalg.norm(x, axis=-1)
    moving = length(old[:, :, :2] - past[:, :, :2]) >= 10
    actual = new[:, :, :2] - old[:, :, :2]
    error = length(actual[:, :, None] - offsets[:, :, :3, 0, :2])
    for label, m in [("moving", live & moving), ("slow", live & ~moving)]:
        print(
            label,
            m.sum(),
            "mean XY error stationary,forward,reverse,teammate",
            length(actual)[m].mean(),
            error[m].mean(0),
            flush=True,
        )
    # Actual horizontal component alone, preserving trigger height and stance.
    xy = old.copy()
    xy[:, :, :2] = new[:, :, :2]
    team = np.arange(10) < 5

    def wall(x):
        return rays(frame, x, (age + 16) / 64)[0]

    left = wall(np.where(team[None, :, None], xy, old))
    right = wall(np.where(team[None, :, None], old, xy))
    horizontal = np.stack(
        [np.where(team[None, :, None], left, right), np.where(team[None, :, None], right, left), wall(xy)], axis=-1
    )
    return wrap(d, mid, log, old, new, delay, r, q, tick, *args, extension=partial(compare, idx, options, horizontal))


def compare(idx, options, horizontal, features, context, u, i, j, trade, changes, a, b):
    edge = idx[u, i, j]
    assert (edge >= 0).all()

    def flags(v):
        p, t, end = v.T
        return np.c_[a & ~t & p & ~end, ~a & ~t & p & end]

    xy = flags(horizontal[u, i, j])
    predicted = [flags(options[edge, k, 0]) for k in range(3)]
    for k, name in enumerate(["close", "open"]):
        print(
            name,
            "actual,XY,forward,actual captured by XY,XY captured by forward,reverse,peer",
            changes[:, k].sum(),
            xy[:, k].sum(),
            predicted[0][:, k].sum(),
            (changes[:, k] & xy[:, k]).sum(),
            *[(xy[:, k] & x[:, k]).sum() for x in predicted],
            flush=True,
        )
        print(
            name,
            "trade XY total, captured by continuation",
            (xy[:, k] & trade).sum(),
            (xy[:, k] & predicted[0][:, k] & trade).sum(),
            flush=True,
        )
    bank = {k: features[k] for k in ("refresh", "updated", "frozen", "reaction", "full", "wall", "change", "late")}
    wall = bank["wall"]
    bank["xy"] = np.c_[wall, xy]
    for label, proj in zip(("forward", "reverse", "peer"), predicted, strict=True):
        bank[label] = np.c_[wall, proj]
        bank["split" + label] = np.c_[wall, xy & ~proj, xy & proj]
    proj = predicted[0]
    bank.update(
        novel=np.c_[wall, xy & ~proj],
        expected=np.c_[wall, xy & proj],
        combined=np.c_[wall, xy, proj],
        miss=np.c_[wall, xy, proj & ~xy],
    )
    tests = [
        ("splitforward", k)
        for k in ("xy", "change", "splitreverse", "splitpeer", "novel", "expected", "wall", "combined", "miss")
    ] + [
        ("xy", "change"),
        ("xy", "forward"),
        ("forward", "reverse"),
        ("forward", "peer"),
        ("combined", "xy"),
        ("miss", "xy"),
        ("novel", "wall"),
        ("expected", "wall"),
    ]
    values = [("splitforward", "direct"), ("splitforward", "change"), ("xy", "direct"), ("combined", "direct")]
    return bank, context, tests, values


if __name__ == "__main__":
    main(
        partial(
            trigger,
            landmark=partial(select, extension=prepare, with_middle=True, with_past=True),
            output="worldkilldrift16",
        ),
        edges=True,
    )
