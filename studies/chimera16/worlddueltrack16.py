"""Historical alignment and timing of the first responding shooter. Development spectator only."""

from functools import partial

import numpy as np
from worldfocusfire16 import OUT, audit, build, degrees, main, rays, run, score
from worldhitrelay16 import poses


def extend(d, delay, age, old, mid, controls, models, x, u, v, live, kind, peer, ready, aim, *, experiment=None):
    n = len(x)
    row = np.arange(n)
    b = (kind == 0).argmax(1)
    s = (kind == 1).argmax(1)
    lag = np.zeros(n, dtype=int)
    lag[u] = np.rint(models["recent"][:, 7] * 32).astype(int)
    stamp = delay - lag
    assert (lag == 0).sum() == 472
    prev, when = poses(d, old, np.maximum(32, stamp - 1))
    prev[stamp == 32] = mid[stamp == 32]
    when[stamp == 32] = 16
    assert ((when < stamp) & (stamp <= delay)).all()
    np.testing.assert_array_equal(prev[:, :, 5] > 0, live)
    print(
        "fallback +16, interval quantiles", (stamp == 32).sum(), np.quantile(stamp - when, [0, 0.5, 0.9, 1]), flush=True
    )
    wall, smoke = rays(d, prev, (age - delay + when) / 64)
    clear = wall & ~smoke & (prev[:, :, 14, None] < 0.1)
    prior = np.exp(-degrees(prev) / 16) * clear
    frozen = x.copy()
    frozen[:, :, 3:5] = prev[:, :, 3:5]
    now = aim[row, s, b]
    before = prior[row, s, b]
    fixed = np.exp(-degrees(frozen)[row, s, b] / 16) * ready[row, s, b]
    swapped = prev.copy()
    swapped[row, s, 3:5] = prev[row, peer[row, s], 3:5]
    wrong = np.exp(-degrees(swapped)[row, s, b] / 16) * clear[row, s, b]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    cadence = np.zeros((n, 3))
    for j, (idx, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [idx, idx + 1])
        _, tick, src, _, gun, kind_event, _ = log[lo:hi].T
        dt = t + delay[j] - tick
        shots = np.unique(dt[(kind_event == 2) & (gun == 1) & (src == s[j]) & (dt >= 0) & (dt < 32)])
        cadence[j] = [0 in shots, len(shots) / 8, np.exp(-shots.min() / 8) if len(shots) else 0.0]
    dist = np.linalg.norm(x[row, b, :3] - x[row, s, :3], axis=1)
    clock = np.c_[cadence, lag / 32, (stamp - when) / 32, delay / 64, np.exp(-dist / 600)]

    def assign(mat):
        values = mat[u].reshape(len(u), -1)
        return np.c_[values * (v == s[u])[:, None], values * (v == b[u])[:, None]]

    count = models["count"]
    timing = np.c_[count, assign(clock)]
    current = np.c_[timing, assign(now)]

    def track(val):
        return np.c_[val, np.minimum(val, now)]

    mats = dict(
        count=count,
        shooter=np.c_[count, assign(now)],
        timing=timing,
        current=current,
        previous=np.c_[timing, assign(before)],
        track=np.c_[current, assign(track(before))],
        fixed=np.c_[current, assign(track(fixed))],
        swap=np.c_[current, assign(track(wrong))],
    )
    refs = dict(
        count="count",
        shooter="count",
        timing="count",
        current="timing",
        previous="current",
        track="current",
        fixed="current",
        swap="track",
    )
    designs = dict(
        matched=controls["matched"], expanded=np.c_[controls["matched"], 0.25 * clock, 0.25 * now, 0.25 * track(before)]
    )
    if experiment is not None:
        return experiment(x, prev, stamp - when, lag, live, peer, ready, s, b, assign, designs, mats, frame=d)
    comparisons = [
        ("shooter", "direct"),
        ("current", "timing"),
        ("track", "current"),
        ("track", "direct"),
        ("swap", "track"),
    ]
    return designs, mats, refs, comparisons, "worlddueltrack16"


def evaluate(lookup, now, mid, d, delay, age, *args, experiment=None):
    take = np.array([lookup[key] for key in zip(d.trigger_row, d.trigger_tick, strict=True)])
    extension = partial(extend, d, delay, age, now[take], mid[take], experiment=experiment)
    audit(d, delay, age, *args, configure=partial(build, age, extension=extension))


def start(frame, k, stop, g, a, truth, models, now, age, initial, mid, *, experiment=None):
    lookup = {key: j for j, key in enumerate(zip(frame.trigger_row, frame.trigger_tick, strict=True))}
    assert len(lookup) == len(frame)
    run(
        frame,
        k,
        stop,
        g,
        a,
        truth,
        models,
        now,
        age,
        audit=partial(score, audit=partial(evaluate, lookup, now, mid, experiment=experiment)),
    )


if __name__ == "__main__":
    main(extension=start, with_state=True, with_history=True)
