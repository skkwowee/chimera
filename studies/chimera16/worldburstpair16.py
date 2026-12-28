"""Discharge continuity and directed damage at +32. Development spectator forecasts."""

import numpy as np
from gapfresh16 import rotate
from worldflashready16 import OUT, main


def tempo(shots):
    # One observation per distinct discharge tick. Zero means no observed shot/pair.
    tick = np.arange(1, 33)
    last = (shots * tick).max(2)
    prev = (shots * tick * (tick < last[:, :, None])).max(2)
    gap = last - prev
    recent = (last > 0) * np.exp((last - 32) / 8)
    pair = (prev > 0) * np.exp(-gap / 8)
    return np.stack([shots.sum(2) / 8, recent, pair, recent * pair], 2)


def events(frame, emit):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    shots = np.zeros((len(frame), 10, 32), bool)
    hp = np.zeros((len(frame), 10, 10))
    for n, (r, t) in enumerate(zip(frame.trigger_row, frame.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, tick, src, dst, gun, kind, damage = log[lo:hi].T
        dt = tick - t
        valid = (gun == 1) & (dt > 0) & (dt <= 32) & (src >= 0) & (src < 10)
        firing = valid & (kind == 2)
        shots[n, src[firing], dt[firing] - 1] = True
        hit = valid & (kind == 0) & (dst >= 0) & (dst < 10) & (damage > 0) & (src // 5 != dst // 5)
        np.add.at(hp[n], (src[hit], dst[hit]), damage[hit] / 100)
    np.testing.assert_array_equal(shots.reshape(len(frame), 10, 2, 16).any(3), emit)
    return shots, hp


def extension(frame, now, g, a, b, hard, emit, clear, aligned):
    shots, hp = events(frame, emit)
    live = now[:, :, 5] > 0
    peer = np.where(live, rotate(live), np.arange(10))
    other = peer[g, a]
    assert live[g, other].all() and (other // 5 == a // 5).all()
    assert (np.sort(peer, axis=1) == np.arange(10)).all()

    def damage(i):
        return np.c_[hp[g, i, b], hp[g, b, i]]

    pair = damage(a)
    rhythm = tempo(shots)
    reverse = tempo(shots[:, :, ::-1])

    def features(i, clock):
        return np.c_[clock[g, i], clock[g, b]]

    time = features(a, rhythm)
    swapped = features(other, rhythm)
    changed = (time != swapped).any(1) | (pair != damage(other)).any(1)
    assert (other[changed] != a[changed]).all()
    common = np.c_[hard, time]
    full = np.c_[common, pair]
    bank = dict(
        hard=hard,
        fire=np.c_[hard, emit[g, a], emit[g, b]],
        tempo=common,
        damage=np.c_[hard, pair],
        pooled=np.c_[common, pair.sum(1)],
        full=full,
        reverse=np.c_[hard, features(a, reverse), pair],
        swap=np.c_[hard, swapped, damage(other)],
        responder=np.c_[hard, rhythm[g, a], pair],
        killer=np.c_[hard, rhythm[g, b], pair],
    )
    groups = dict(
        all=np.ones(len(a), bool),
        clear_aim=clear & aligned,
        swappable=other != a,
        single=other == a,
        changed=changed,
        outgoing=pair[:, 0] > 0,
        incoming=pair[:, 1] > 0,
        exchange=pair.sum(1) > 0,
        repeat=shots[g, a].sum(1) >= 2,
    )
    refs = {name: "full" for name in ["reverse", "swap", "responder", "killer", "pooled"]}
    return bank, groups, refs


if __name__ == "__main__":
    main(extension=extension, output="worldburstpair16")
