"""Emission timing and directed hits before a potential opening trade. Development only."""

from functools import partial

import numpy as np
from history16 import OUT
from worldturntrade16 import run, turns


def cues(t, ix, q, k, f, current):
    r = t["r"][ix]
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    with np.load(OUT / "demosound-local.npz") as z:
        available = z["available"][r]
    # recent first, matching exactfield16. Rebuild all counts as an alignment test.
    hits = np.zeros((len(ix), 2, 10, 10), int)
    decayed = np.zeros((len(ix), 4, 4))
    counts = np.zeros((len(ix), 2, 10, 2), int)
    for j, key in enumerate(r):
        l, h = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, a, b, gun, kind, hp = log[l:h].T
        age = t["tick"][ix[j]] + 64 - stamp
        valid = (age >= 0) & (age < 64) & (a >= 0)
        sel = valid & (kind == 0) & (gun == 1) & (hp > 0) & (b >= 0) & (a // 5 != b // 5)
        # Quarter-second half-life for recent emissions and directed hit counts.
        emit = valid & (kind == 2) & (gun == 1)
        for col, mask in enumerate([emit, emit, sel & (b == k[j]), sel & (a == k[j])]):
            slot = b if col == 3 else a
            ids = np.full(4, k[j]) if col == 1 else f[j]
            decayed[j, :, col] = (ids[:, None] == slot[mask]) @ np.exp2(-age[mask] / 16)
        np.add.at(hits[j], (age[sel] // 32, a[sel], b[sel]), 1)
        for col, mask in enumerate([(kind == 2) & (gun == 1), kind == 3]):
            m = valid & mask
            np.add.at(counts[j, :, :, col], (age[m] // 32, a[m]), 1)
    cache = t["cues"][ix]
    np.testing.assert_array_equal(counts, cache[:, :, :, :2])
    np.testing.assert_array_equal(hits.sum(3), cache[:, :, :, 2])
    np.testing.assert_array_equal(hits.sum(2), cache[:, :, :, 3])

    def pair(m):
        return np.stack([m[q[:, None], :, f], np.repeat(m[q, :, k][:, None], 4, 1)], 3)

    fire = pair(counts[:, :, :, 0])
    steps = pair(counts[:, :, :, 1]) * available[:, None, None, None]
    directed = np.stack([hits[q[:, None], :, f, k[:, None]], hits[q[:, None], :, k[:, None], f]], 3)
    marginal = cache[q[:, None], :, f, 2:]

    def block(*items):
        return np.log1p(np.concatenate(items, 3).reshape(len(ix), 4, -1))

    def augment(z):
        return np.concatenate([current, z], 2)

    joint = block(fire, directed)
    pooled = block(fire.sum(2, keepdims=True), directed.sum(2, keepdims=True))
    coverage = np.broadcast_to(available[:, None, None], (len(ix), 4, 1))
    audio = np.concatenate([joint, coverage, block(steps)], 2)
    bank = dict(
        now=current,
        decay=augment(np.log1p(decayed)),
        wrong=augment(np.log1p(np.roll(decayed, 1, axis=1))),
        rapid=augment(np.log1p(decayed[:, :, :2])),
        fire=augment(block(fire)),
        damage=augment(block(directed)),
        full=augment(joint),
        pooled=augment(pooled),
        recent=augment(block(fire[:, :, :1], directed[:, :, :1])),
        early=augment(block(fire[:, :, 1:], directed[:, :, 1:])),
        peer=augment(np.roll(joint, 1, axis=1)),
        marginal=augment(block(fire, marginal)),
        audio=augment(audio),
        coverage=augment(np.concatenate([joint, coverage], 2)),
    )
    tests = [("full", key) for key in bank if key not in ("full", "audio", "coverage")] + [
        ("audio", "coverage"),
        ("fire", "now"),
        ("damage", "now"),
        ("recent", "now"),
        ("decay", "now"),
        ("decay", "wrong"),
        ("decay", "rapid"),
        ("decay", "recent"),
        ("rapid", "now"),
    ]
    value = [("full", "direct"), ("full", "now"), ("aux", "neural"), ("aux", "sham"), ("aux", "direct")]
    return bank, tests, value, joint.max(1)


if __name__ == "__main__":
    run(partial(turns, builder=cues), "worldcuetrade16")
