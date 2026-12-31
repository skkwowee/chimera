"""Smoke and flash alignment given shots and damage through the +32 landmark. Development only."""

import numpy as np
from worldfallback16 import OUT, rotate, run, score


def actions(d, enemy):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    shots, hit, dealt = np.zeros((3, len(d), 10))
    own = np.zeros(len(d))
    for j, (key, t) in enumerate(zip(d.kill_row, d.kill_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, s, b, gun, kind, hp = log[lo:hi].T
        dt = tick - t
        k = s[(dt == 0) & (kind == 1)].item()
        assert 0 <= k < 10 and not enemy[j, k]
        sel = (dt > 0) & (dt <= 32) & (gun == 1) & (s >= 0) & (s < 10)
        fire = sel & (kind == 2)
        np.add.at(shots[j], s[fire], 1)
        own[j] = shots[j, k]
        damage = sel & (kind == 0) & (hp > 0) & (b >= 0) & (b < 10)
        inbound = damage & (b == k)
        outbound = damage & (s == k)
        np.add.at(hit[j], s[inbound], hp[inbound])
        np.add.at(dealt[j], b[outbound], hp[outbound])
    return shots * enemy / 6, hit * enemy / 100, dealt * enemy / 100, own / 6


def study(d, delay, enemy, start, current, prev, seen, a, b, prior, threat, early, late):
    n = len(d)
    r = np.arange(n)[:, None]
    shots, hit, dealt, own = actions(d, enemy)

    def channels(wall, clear, extra):
        fog, flash, aim = extra
        smoke = wall & fog
        blind = wall & flash
        masked = wall & ~clear
        np.testing.assert_array_equal(masked, smoke | blind)
        return np.c_[smoke.sum(1), blind.sum(1)], [masked, smoke & ~blind, blind & ~smoke, smoke & blind], aim

    u, m, x = channels(prev, a, early)
    v, q, y = channels(seen, b, late)
    base = np.c_[current, start[:, 3:], prev.sum(1), seen.sum(1), u, v]
    perm = np.where(enemy, rotate(enemy), np.arange(10))
    np.testing.assert_array_equal(np.sort(perm, axis=1), np.broadcast_to(np.arange(10), perm.shape))

    def strength(i, left=x, right=y):
        return np.c_[(m[i] * left).max(1), (q[i] * right).max(1)]

    joint, smoke, flash, dual = [strength(i) for i in range(4)]

    def recent(mask):
        return np.c_[(shots * mask).sum(1), (hit * mask).sum(1), (dealt * mask).sum(1)]

    fire = np.c_[base, own, shots.sum(1)]
    contact = np.c_[fire, hit.sum(1), dealt.sum(1), recent(q[1]), recent(q[2]), recent(q[3])]
    split = np.c_[contact, smoke, flash, dual]
    masked = q[0] * y
    cont = np.c_[(masked * a).max(1), (masked * prior).max(1)]
    activity = np.c_[(masked * shots).max(1), (masked * hit).max(1), (masked * dealt).max(1)]
    bank = dict(
        base=base,
        original=np.c_[base, joint],
        fire=fire,
        contact=contact,
        joint=np.c_[contact, joint],
        smoke=np.c_[contact, smoke],
        flash=np.c_[contact, flash],
        split=split,
        wrong=np.c_[contact, strength(0, x[r, perm], y[r, perm])],
        initial=np.c_[contact, joint[:, 0]],
        latest=np.c_[contact, joint[:, 1]],
        continuous=np.c_[split, cont],
        active=np.c_[split, activity],
        raw=np.c_[contact, (prev * x).max(1), (seen * y).max(1)],
    )
    bank["raw_joint"] = np.c_[bank["raw"], joint]
    bank["raw_split"] = np.c_[bank["raw"], smoke, flash, dual]
    pairs = [
        ("raw_joint", "raw"),
        ("raw_split", "raw"),
        ("base", "base"),
        ("original", "base"),
        ("fire", "base"),
        ("contact", "fire"),
        ("joint", "contact"),
        ("joint", "wrong"),
        ("wrong", "contact"),
        ("smoke", "contact"),
        ("flash", "contact"),
        ("split", "joint"),
        ("split", "smoke"),
        ("split", "flash"),
        ("latest", "contact"),
        ("initial", "contact"),
        ("joint", "latest"),
        ("continuous", "split"),
        ("active", "split"),
        ("raw", "contact"),
        ("joint", "raw"),
    ]
    flag = (m[0] | q[0]).any(1)
    print(
        "flag,smoke only lines,flash only lines,dual lines",
        flag.sum(),
        *[(m[i] | q[i]).any(1).sum() for i in [1, 2, 3]],
    )
    print(
        "flagged now, previously clear, same opponent fired, hit, took damage",
        q[0].any(1).sum(),
        *[(q[0] & z).any(1).sum() for z in [a, shots > 0, hit > 0, dealt > 0]],
        flush=True,
    )
    score(
        d,
        bank,
        delay,
        pairs,
        [
            ("all", np.ones(n, bool)),
            ("flag", flag),
            ("quiet", q[0].any(1) & ~(q[0] & ((shots + hit + dealt) > 0)).any(1)),
            ("smoke", (m[1] | q[1]).any(1)),
            ("flash", (m[2] | q[2]).any(1)),
        ],
        [(1, 1), (1, 5), (32, 5)],
        "worldutilitytrade16_scores.csv",
    )


if __name__ == "__main__":
    run(extension=study)
