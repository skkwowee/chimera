"""Which role's post-kill turns add information? Development spectator only."""

from functools import partial

import numpy as np
from worldrevenge16 import OUT, degrees, main, rays, rotate
from worldrevmove16 import study


def cues(d):
    shots = np.zeros((len(d), 10))
    damage = np.zeros((len(d), 10, 10))
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    for q, (key, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(events[:, 0], [key, key + 1])
        _, tick, a, b, gun, kind, hp = events[lo:hi].T
        valid = (tick > t) & (tick <= t + 16) & (gun == 1) & (a >= 0) & (a < 10)
        fire = valid & (kind == 2)
        assert (b[fire] == -1).all()
        np.maximum.at(shots[q], a[fire], np.exp((tick[fire] - t - 16) / 12))
        hit = valid & (kind == 0) & (b >= 0) & (b < 10) & (a // 5 != b // 5) & (hp > 0)
        np.add.at(damage[q], (a[hit], b[hit]), hp[hit] / 100)
    print("fire and damage rows", shots.any(1).sum(), damage.any((1, 2)).sum(), flush=True)
    return shots, damage


def prepare(d, now, past, age, live, k, u, i, j, full, *, updated, selector=None):
    shots, damage = cues(d)
    wall, smoke = rays(d, updated, (age + 16) / 64)
    clear = wall & ~smoke & (updated[:, :, 14, None] < 0.1)
    ready = (updated[:, :, 8] > 0) & (updated[:, :, 9] == 0)
    near = np.exp(-np.linalg.norm(updated[u, i, :3] - updated[u, j, :3], axis=1) / 600)

    def features(angles):
        x = updated.copy()
        x[:, :, 3:5] = angles
        aim = np.exp(-degrees(x) / 16)

        def pair(a, b):
            return np.c_[clear[u, a, b], aim[u, a, b], clear[u, a, b] * aim[u, a, b]]

        return np.c_[full, near, pair(i, j), pair(j, i), x[u, i, 5] / 100, x[u, j, 5] / 100, ready[u, i], ready[u, j]]

    flags = np.c_[shots[u, i], shots[u, j], damage[u, i, j], damage[u, j, i]]
    base = now[:, :, 3:5]
    angles = updated[:, :, 3:5]
    roles = np.where(np.arange(10) == k[:, None], 1, np.where(np.arange(10) // 5 == k[:, None] // 5, 2, 4))
    if selector is not None:
        return selector(d, past, age, live, k, roles, shots, base, angles, features, flags)
    opts = {"state": features(angles)}
    for mask in range(8):
        pose = np.where(((roles & mask) > 0)[:, :, None], angles, base)
        opts[str(mask)] = np.c_[features(pose), flags]
    delta = (angles - base + 180) % 360 - 180
    other = rotate(live)
    assert (other[u, i] != i).all()
    opts["swap"] = np.c_[features(base + delta[np.arange(len(d))[:, None], other]), flags]
    np.testing.assert_array_equal(opts["7"][:, :-4], opts["state"])
    return partial(compare, opts)


def compare(opts, split, masks, ids, full, u, slot, first, labels, truth, lag, y, design, p, report, calls):
    pairs = [("7", "state"), ("7", "0"), ("7", "swap")] + [("7", str(7 - bit)) for bit in [1, 2, 4]]
    scores = study(
        opts,
        split,
        masks,
        ids,
        full,
        u,
        slot,
        first,
        labels,
        truth,
        lag,
        y,
        design,
        p,
        report,
        calls,
        comparisons=pairs,
    )
    for task in scores["7"]:
        total = np.zeros(len(y))
        for bit, name in [(1, "killer"), (2, "support"), (4, "opponents")]:
            on = np.zeros(len(y))
            off = np.zeros(len(y))
            for mask in range(8):
                if mask & bit:
                    continue
                weight = 1 / 6 if mask.bit_count() == 1 else 1 / 3
                on += weight * scores[str(mask + bit)][task]
                off += weight * scores[str(mask)][task]
            total += on - off
            report(task, name, "role_off", on, off)
        np.testing.assert_allclose(total, scores["7"][task] - scores["0"][task], atol=1e-12)


if __name__ == "__main__":
    main(prepare=prepare, quarter=True, prefix="worldrevrole16")
