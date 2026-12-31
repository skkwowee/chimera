"""Is persistent exposure useful after controlling both endpoint counts? Development only."""

import numpy as np
from worldfallback16 import rotate, run, score


def study(d, delay, enemy, start, current, prev, seen, a, b, prior, threat, early, late):
    n = len(d)
    r = np.arange(n)[:, None]
    count = enemy.sum(1)
    assert (count > 0).all() and (a <= prev).all() and (b <= seen).all()
    np.testing.assert_array_equal(start[:, 17], a.sum(1))
    np.testing.assert_array_equal(current[:, 17], b.sum(1))
    both = np.c_[current, start[:, 3:]]
    blind = np.delete(both, [17, current.shape[1] + 17 - 3], axis=1)
    raw = np.c_[prev.sum(1), seen.sum(1)]
    screened = np.c_[a.sum(1), b.sum(1)]
    counts = np.c_[both, raw]
    # Under uniform reassignment the mean shared count is old * new / live.
    expected = np.c_[raw.prod(1), screened.prod(1)] / count[:, None]

    def overlap(x, y):
        return np.c_[(x & seen).sum(1), (y & b).sum(1)]

    real = overlap(prev, a)
    perm = np.where(enemy, rotate(enemy), np.arange(10))
    np.testing.assert_array_equal(np.sort(perm, axis=1), np.broadcast_to(np.arange(10), perm.shape))
    swap = overlap(prev[r, perm], a[r, perm])
    lo = np.maximum(0, np.c_[raw.sum(1), screened.sum(1)] - count[:, None])
    hi = np.c_[raw.min(1), screened.min(1)]
    possible = (lo < hi).any(1)
    for z in [real, swap, expected]:
        assert (z >= lo).all() and (z <= hi).all()
    np.testing.assert_array_equal(real[~possible], swap[~possible])
    # Reassign initial aim only within the initially screened-in, ammo-ready set.
    active = prior > 0
    peer = np.where(active, rotate(active), np.arange(10))
    alt = prior[r, peer]
    np.testing.assert_array_equal(np.sort(alt, axis=1), np.sort(prior, axis=1))
    align = (prior * threat).max(1)
    wrong = (alt * threat).max(1)
    shared = np.c_[counts, expected]
    matched = np.c_[shared, real - expected]

    def channels(wall, clear, extra):
        fog, flash, aim = extra
        np.testing.assert_array_equal(wall & ~fog & ~flash, clear)
        blocked = wall & ~clear
        return np.c_[
            (wall & fog).sum(1), (wall & flash).sum(1), (blocked * aim).max(1), (blocked * aim[r, perm]).max(1)
        ]

    cue = np.c_[channels(prev, a, early), channels(seen, b, late)]
    separated = np.c_[counts, cue[:, [0, 1, 4, 5]]]
    print("smoke,flash", (cue[:, [0, 4]] > 0).any(1).sum(), (cue[:, [1, 5]] > 0).any(1).sum(), flush=True)
    bank = dict(
        smoke=np.c_[counts, cue[:, [0, 4]]],
        flash=np.c_[counts, cue[:, [1, 5]]],
        separated=separated,
        blocked=np.c_[separated, cue[:, [2, 6]]],
        misaligned=np.c_[separated, cue[:, [3, 7]]],
        blind=blind,
        geometry=np.c_[blind, raw],
        screened=both,
        counts=counts,
        expected=shared,
        overlap=matched,
        rotated=np.c_[shared, swap - expected],
        aim=np.c_[matched, align],
        wrong=np.c_[matched, wrong],
        any_line=np.c_[shared, raw > 0, screened > 0],
        binary_overlap=np.c_[matched, raw > 0, screened > 0],
    )
    pairs = [
        ("smoke", "counts"),
        ("flash", "counts"),
        ("separated", "counts"),
        ("blocked", "separated"),
        ("blocked", "misaligned"),
        ("misaligned", "separated"),
        ("blind", "blind"),
        ("geometry", "blind"),
        ("screened", "blind"),
        ("counts", "geometry"),
        ("counts", "screened"),
        ("expected", "counts"),
        ("overlap", "expected"),
        ("rotated", "expected"),
        ("overlap", "rotated"),
        ("aim", "overlap"),
        ("aim", "wrong"),
        ("wrong", "overlap"),
        ("any_line", "expected"),
        ("binary_overlap", "any_line"),
    ]
    print(
        "possible, changed, multi aim, changed aim",
        possible.sum(),
        (real != swap).any(1).sum(),
        (active.sum(1) > 1).sum(),
        (align != wrong).sum(),
        flush=True,
    )
    score(
        d,
        bank,
        delay,
        pairs,
        [("all", np.ones(n, bool)), ("possible", possible), ("multi", active.sum(1) > 1)],
        [(1, 1), (1, 5), (32, 5)],
        "worldlineoverlap16_scores.csv",
    )


if __name__ == "__main__":
    run(extension=study)
