"""Does matching recent damage sources to current aim matter? Development spectator only."""

from functools import partial

import numpy as np
from worldfreshhp16 import OUT, audit, configure, main, run, score
from worldvictimcue16 import degrees, rays, rotate


def damage(d, delay):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    total = np.zeros((len(d), 10, 10))
    for j, (idx, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [idx, idx + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        dt = tick - t - delay[j]
        use = (
            (dt <= 0)
            & (dt > -32)
            & (gun == 1)
            & (kind == 0)
            & (hp > 0)
            & (s >= 0)
            & (s < 10)
            & (v >= 0)
            & (v < 10)
            & (s // 5 != v // 5)
        )
        np.add.at(total[j], (s[use], v[use]), hp[use] / 100)
    return total


def build(age, d, delay, lag, x, r, bank, u, v, z, context, kind, role, inputs, *, extension=None):
    designs, mats, *_ = configure(d, delay, lag, x, r, bank, u, v, z, context, kind, role, inputs)
    base = mats["recent"]
    total = damage(d, delay)
    np.testing.assert_allclose(total.sum(1)[u, v], base[:, -1])
    np.testing.assert_allclose(total.sum(2)[u, v], base[:, -2])
    wall, smoke = rays(d, x, (age - lag) / 64)
    live = x[:, :, 5] > 0
    slots = np.arange(10)
    ready = wall & ~smoke & (x[:, :, 14, None] < 0.1) & (slots[:, None] // 5 != slots[None, :] // 5)
    aim = np.exp(-degrees(x) / 16) * ready
    np.testing.assert_allclose(aim.max(1)[u, v], base[:, 10])
    peer = np.where(live, rotate(live), slots)
    np.testing.assert_array_equal(np.sort(peer, axis=1), np.broadcast_to(slots, live.shape))
    row = np.arange(len(d))[:, None]
    hit = total > 0
    first = (kind[:, :, None] == 1) & (kind[:, None, :] == 0)
    assert (hit & first).sum() == len(d)
    counts = np.c_[hit.sum(1)[u, v], hit.sum(2)[u, v], ready.sum(1)[u, v], ready.sum(2)[u, v]]

    def match(h, a):
        return np.c_[
            (h * a).max(1)[u, v], ((~h) * a).max(1)[u, v], (h * a).max(2)[u, v], (h * a.transpose(0, 2, 1)).max(1)[u, v]
        ]

    paired = match(hit, aim)

    # Permute only incoming source links for the first two columns.
    def swapped(h, a):
        return np.c_[match(h, a)[:, :2], paired[:, 2:]]

    wrong = swapped(hit[row, peer], aim)
    wrongaim = swapped(hit, aim[row, peer])
    multi = (live[u] & (slots // 5 != v[:, None] // 5)).sum(1) >= 2
    print(
        "live, multiple opponents, multiple hitters, multiple clear, changed damage, changed aim",
        len(u),
        multi.sum(),
        (counts[:, 0] > 1).sum(),
        (counts[:, 2] > 1).sum(),
        (paired != wrong).any(1).sum(),
        (paired != wrongaim).any(1).sum(),
        flush=True,
    )
    common = np.c_[base, counts]
    models = dict(
        recent=base,
        count=common,
        pair=np.c_[common, paired],
        other=np.c_[common, match(hit & ~first, aim)],
        swap=np.c_[common, wrong],
        swapaim=np.c_[common, wrongaim],
    )
    refs = dict(recent="recent", count="recent", pair="count", other="count", swap="pair", swapaim="pair")
    pooled = np.zeros((len(d), 4, 8))
    np.maximum.at(pooled, (u, kind[u, v]), np.c_[counts, paired])
    controls = dict(shrink=designs["shrink"], matched=np.c_[designs["shrink"], 0.25 * pooled.reshape(len(d), -1)])
    if extension is not None:
        return extension(controls, models, x, u, v, live, kind, peer, ready, aim)
    return (
        controls,
        models,
        refs,
        [("recent", "direct"), ("pair", "recent"), ("pair", "direct"), ("swap", "pair")],
        "worldfocusfire16",
    )


def evaluate(d, delay, age, *args):
    audit(d, delay, age, *args, configure=partial(build, age))


if __name__ == "__main__":
    main(extension=partial(run, audit=partial(score, audit=evaluate)), with_state=True)
