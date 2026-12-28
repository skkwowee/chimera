"""Post-kill crouch conditional on firing timing and displacement. Development only."""

from functools import partial

import numpy as np
from worldkillwithdraw16 import main, select, trigger, wrap


def prepare(d, mid, log, old, new, delay, r, q, tick, *args, past, extension=None):
    live = old[:, :, 5] > 0
    assert (past[:, :, 5][live] > 0).all()
    shots = np.zeros((*live.shape, 4))
    for n in q:
        lo, hi = np.searchsorted(log[:, 0], [r[n], r[n] + 1])
        _, stamp, src, _, gun, kind, _ = log[lo:hi].T
        dt = stamp - tick[n]
        take = (kind == 2) & (gun == 1) & (src >= 0) & (src < 10) & (dt > -16) & (dt <= delay)
        s, t = np.unique(np.c_[src[take], dt[take]], axis=0).T
        bins = np.where(t <= 0, (t + 15) // 8, 2 + (t - 1) // (delay // 2))
        assert (t <= delay).all() and (bins < 4).all()
        np.add.at(shots[n], (s, bins), 1)
    return wrap(
        d,
        mid,
        log,
        old,
        new,
        delay,
        r,
        q,
        tick,
        *args,
        extension=partial(compare, past, old, mid, new, shots, extension=extension, delay=delay),
    )


def compare(past, old, mid, new, shots, features, context, u, i, j, trade, changes, a, b, *, extension=None, delay=16):
    bank = {k: features[k] for k in ("refresh", "updated", "frozen", "reaction", "full", "change")}
    base = bank["change"]
    live = old[:, :, 5] > 0
    killer = np.zeros_like(live)
    killer[u[trade], j[trade]] = True
    assert killer.sum() == len(old)
    v = (old[:, :, :2] - past[:, :, :2]) / 2
    x = mid[:, :, :2] - old[:, :, :2]
    y = new[:, :, :2] - mid[:, :, :2]
    speed = lambda z: np.linalg.norm(z, axis=2).clip(0, 50)
    p, e, l = map(speed, (v, x, y))
    reverse = np.maximum(-(x * y).sum(2), 0) / (e * l).clip(1)
    motion = np.stack(
        [
            p / 30,
            e / 30,
            l / 30,
            (p - l).clip(0) / 30,
            (e - l).clip(0) / 30,
            reverse.clip(0, 1),
            abs(new[:, :, 2] - old[:, :, 2]).clip(0, 64) / 64,
        ],
        2,
    )
    sustained = (shots[:, :, 2] > 0) & (shots[:, :, 3] > 0)
    ceased = shots[:, :, 2:].sum(2) == 0
    fire = np.dstack([np.log1p(shots[:, :, :3]), sustained, ceased])
    prior, middle, current = [z[:, :, 11] for z in (old, mid, new)]
    # The +8 run has no midpoint pose, so omit two-window movement diagnostics.
    if delay == 16:
        for name, m in [("killer", killer), ("other", live & ~killer)]:
            upright = m & (prior < 0.1)
            for group, flag in [("both", sustained), ("one", ~sustained & ~ceased), ("neither", ceased)]:
                use = upright & flag
                print(
                    name,
                    group,
                    "upright at trigger, duck >=.5 at +16, final displacement <5, both",
                    use.sum(),
                    (use & (current >= 0.5)).sum(),
                    (use & (l < 5)).sum(),
                    (use & (l < 5) & (current >= 0.5)).sum(),
                    flush=True,
                )

    def pair(x):
        return np.c_[x[u, i], x[u, j]]

    # Rotate final posture within living teammates except the trigger killer.
    swap = current.copy()
    for n in range(len(old)):
        for side in (0, 1):
            idx = np.flatnonzero(live[n] & ~killer[n] & (np.arange(10) // 5 == side))
            assert len(idx) > 1
            swap[n, idx] = current[n, np.roll(idx, 1)]
    history = np.c_[pair(prior), pair(current)]
    controlled = np.c_[base, pair(fire), pair(motion)]
    stack = np.c_[controlled, history]
    start = np.c_[controlled, pair(prior)]
    bank.update(
        history=np.c_[base, history],
        fire=np.c_[base, pair(fire)],
        motion=np.c_[base, pair(motion)],
        controlled=controlled,
        firing=np.c_[base, pair(fire), history],
        moving=np.c_[base, pair(motion), history],
        start=start,
        middle=np.c_[start, pair(middle)],
        stack=stack,
        allposes=np.c_[stack, pair(middle)],
        wrong=np.c_[start, pair(swap)],
        others=np.c_[start, pair(current * ~killer)],
        leader=np.c_[start, pair(current * killer)],
        burst=np.c_[stack, pair(current * sustained)],
        slow=np.c_[stack, pair(current * (l < 5))],
    )
    tests = [
        ("stack", k)
        for k in ("change", "controlled", "start", "middle", "history", "wrong", "others", "leader", "firing", "moving")
    ] + [
        ("allposes", "middle"),
        ("allposes", "stack"),
        ("firing", "fire"),
        ("moving", "motion"),
        ("burst", "stack"),
        ("slow", "stack"),
        ("controlled", "change"),
        ("history", "change"),
    ]
    values = [("stack", "direct"), ("stack", "history"), ("controlled", "direct"), ("burst", "direct")]
    # Isolate the extra timing signal. Aggregate post-kill fire is already shared.
    h = bank["history"]
    pre = pair(np.log1p(shots[:, :, :2]))
    post = pair(fire[:, :, 2:])
    bank.update(
        pre=np.c_[h, pre],
        post=np.c_[h, post],
        window=np.c_[h, pair(sustained), pair(ceased)],
        first=np.c_[base, pair(fire), pair(prior)],
        half=np.c_[base, pair(fire), pair(prior), pair(middle)],
    )
    tests.extend([("firing", k) for k in ("change", "history", "pre", "post", "window", "first", "half")])
    values.extend([("firing", "direct"), ("firing", "history")])
    if extension is not None:
        return extension(bank, context, new, killer, shots, u, i, j)
    return bank, context, tests, values


if __name__ == "__main__":
    main(
        partial(
            trigger,
            landmark=partial(select, extension=prepare, with_middle=True, with_past=True),
            output="worldkillbraced16",
        ),
        edges=True,
    )
