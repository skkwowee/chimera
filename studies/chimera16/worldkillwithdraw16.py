"""Separate movement by the exposed target from movement by opponents. Development only."""

from functools import partial

import numpy as np
from worldkillcue16 import cues, main, select, trigger
from worldkillrays16 import elapsed, rays


def wrap(d, mid, log, old, new, delay, r, q, tick, *args, extension=None):
    assert delay in (8, 16)
    np.testing.assert_array_equal(mid[:, :, 5] > 0, old[:, :, 5] > 0)
    frame, age = elapsed(d, r, tick)
    team = np.arange(10) < 5

    # Source eye to target head or torso. Hybrid rays move only one team.
    def wall(x, dt):
        return rays(frame, x, (age + dt) / 64)[0]

    start = wall(old, 0)
    end = wall(new, delay)
    middle = end if delay == 8 else wall(mid, 8)
    left = wall(np.where(team[None, :, None], new, old), delay)
    right = wall(np.where(team[None, :, None], old, new), delay)
    actor = np.where(team[None, :, None], left, right)
    target = np.where(team[None, :, None], right, left)
    return cues(
        log,
        old,
        new,
        delay,
        r,
        q,
        tick,
        *args,
        extension=partial(exposure, start, middle, end, actor, target, extension=extension),
    )


def exposure(
    start, middle, end, actor, target, features, context, shooter, u, i, j, swap, encode, early, late, *, extension=None
):
    n = len(start)
    a, m, b, p, t = [v[u, i, j] for v in (start, middle, end, actor, target)]
    clear0 = features["origin"][:, 17] > 0
    clear1 = features["reaction"][:, 17] > 0
    assert not ((clear0 & ~a) | (clear1 & ~b)).any()

    def count(x):
        result = np.zeros((n, 10), int)
        np.add.at(result, (u, j), x)
        return result

    old, now, only_target, only_actor, visible = [count(x) for x in (a, b, t, p, clear1)]
    q = np.arange(n)

    def killer(x):
        return x[q, shooter]

    trade = j == shooter[u]
    for name, mask in [
        ("start", a),
        ("end", b),
        ("blocked by target only", a & ~t & p & ~b),
        ("opened by actor only", ~a & ~t & p & b),
        ("reopened", a & ~t & b),
        ("transient", ~a & m & ~b),
    ]:
        print(name, mask.sum(), "trade edges/reads", sum(mask & trade), len(np.unique(u[mask & trade])), flush=True)
    print(
        "killer exposed start then none, target alone removes all, opponent movement alone retains some",
        ((killer(old) > 0) & (killer(now) == 0)).sum(),
        ((killer(old) > 0) & (killer(now) == 0) & (killer(only_target) == 0)).sum(),
        ((killer(old) > 0) & (killer(now) == 0) & (killer(only_target) == 0) & (killer(only_actor) > 0)).sum(),
        flush=True,
    )
    print(
        "killer multiple wall rays at start,end,clear at end",
        *[(killer(x) >= 2).sum() for x in (old, now, visible)],
        flush=True,
    )
    bank = {k: features[k] for k in ("refresh", "updated", "frozen", "reaction", "ready", "full", "late")}
    base = bank["full"]

    def pair(*xs):
        return np.column_stack([x[u, h] for x in xs for h in (i, j)])

    def add(*xs):
        return np.column_stack([base, *xs])

    history = np.c_[a, b]
    rays0 = add(history)
    changes = np.c_[a & ~t & p & ~b, ~a & ~t & p & b]
    idx = np.full(start.shape, -1)
    idx[u, i, j] = np.arange(len(u))
    alt = idx[u, swap[u, i], swap[u, j]]
    assert (alt >= 0).all()
    bank.update(
        wall=rays0,
        mid=add(history, m),
        target=add(history, t),
        actor=add(history, p),
        both=add(history, t, p),
        wrong=add(history, t[alt], p[alt]),
        change=add(history, changes),
        killer=add(history, changes * trade[:, None]),
        multi=add(pair(old, now)),
        clear=add(pair(count(clear0), visible)),
        pressure=add(pair(old, now, only_target, only_actor)),
        extra=add(now[u, j] - b.astype(int), now[u, i] - end[u, j, i].astype(int)),
    )
    tests = [("both", k) for k in ("full", "wall", "mid", "target", "actor", "wrong", "change", "killer")] + [
        ("wall", "full"),
        ("mid", "wall"),
        ("target", "wall"),
        ("actor", "wall"),
        ("change", "wall"),
        ("killer", "wall"),
        ("multi", "full"),
        ("pressure", "multi"),
        ("multi", "clear"),
        ("extra", "full"),
    ]
    values = [("both", "direct"), ("both", "full"), ("pressure", "direct"), ("killer", "direct")]
    bank.update(
        transition=add(history, a & ~b, ~a & b),
        escape=add(history, changes[:, 0]),
        pursue=add(history, changes[:, 1]),
        opposite=add(history, a & t & ~p & ~b, ~a & t & ~p & b),
        swapped=add(history, changes[alt]),
        outside=add(history, changes * ~trade[:, None]),
    )
    tests.extend(
        [("change", k) for k in ("full", "transition", "escape", "pursue", "opposite", "swapped", "outside", "killer")]
    )
    values.extend([("change", "direct"), ("change", "full")])
    if extension is not None:
        return extension(bank, context, u, i, j, trade, changes, a, b)
    return bank, context, tests, values


if __name__ == "__main__":
    main(
        partial(trigger, landmark=partial(select, extension=wrap, with_middle=True), output="worldkillwithdraw16"),
        edges=True,
    )
