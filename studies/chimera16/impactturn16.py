"""Separate changes in shooter alignment before a sampled teammate injury.

Over the final strictly pre-impact 125 ms interval, move the two positions
first, holding helper orientation at its earlier value. Then rotate the
helper at fixed final positions. The two signed improvements sum to the
observed alignment change. This ordering assigns any interaction to the
rotation step. Positive means closer alignment. Lag uses the prior interval
and wrong rotates the final improvement among eligible helpers in the same
injury. Identity of the shooter is given. Aim does not establish awareness.
"""

import numpy as np
from history16 import OUT
from social16 import peer_index


def features(d, h, r, j, idx, k):
    """Return helper-level supplemental features in candidates order."""
    r, j, idx, k = map(np.asarray, (r, j, idx, k))
    assert len(d) == len(h) and r.shape == j.shape and idx.shape == k.shape
    assert ((j[idx] != k) & (j[idx] // 5 == k // 5)).all()
    event = np.load(OUT / "retaliate-local.npz")["event"]
    rows = r[idx]
    victim = j[idx]
    age, src = event[rows, victim, :2].T
    assert ((age >= 33) & (age <= 96) & (src // 5 != k // 5)).all()
    t = 15 - age // 8
    assert ((t >= 2) & ((16 - t) * 8 > age) & ((16 - t) * 8 <= age + 8)).all()
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    frames = t[:, None] - np.arange(3)
    x = pose[rows[:, None], frames, k[:, None]].astype(float)
    y = pose[rows[:, None], frames, src[:, None]].astype(float)
    assert (x[:, :, 5] > 0).all() and (y[:, :, 5] > 0).all()
    rel = y[:, :, :3] - x[:, :, :3]

    def alignment(observer, direction):
        yaw, pitch = np.deg2rad(observer[:, 3:5]).T
        unit = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        cosine = (direction * unit).sum(1) / np.linalg.norm(direction, axis=1).clip(min=1)
        error = np.rad2deg(np.arccos(cosine.clip(-1, 1)))
        return np.c_[-error / 90, np.exp(-error / 10), np.exp(-error / 3)]

    now = alignment(x[:, 0], rel[:, 0])
    old = alignment(x[:, 1], rel[:, 1])
    moved = alignment(x[:, 1], rel[:, 0])
    lag = old - alignment(x[:, 2], rel[:, 1])
    turn = now - moved
    translation = moved - old
    np.testing.assert_allclose(turn + translation, now - old, atol=1e-12)

    def speed(v):
        return np.linalg.norm(v[:, 0, :2] - v[:, 1, :2], axis=1) * 8 / 250

    gap = np.linalg.norm(rel[:, 0], axis=1)
    assist = np.linalg.norm(pose[rows, t, victim, :3] - x[:, 0, :3], axis=1)
    current = np.c_[
        now,
        alignment(y[:, 0], -rel[:, 0]),
        np.exp(-gap / 800),
        np.exp(-assist / 800),
        speed(x),
        speed(y),
        now[:, 1] * (speed(x) < 0.28),
    ]
    lookup = np.full((len(r), 10), -1)
    lookup[idx, k] = np.arange(len(idx))
    alt = lookup[idx, peer_index(lookup >= 0)[idx, k]]
    np.testing.assert_array_equal(np.sort(alt), np.arange(len(idx)))
    np.testing.assert_array_equal(idx[alt], idx)
    out = dict(
        current=current,
        turn=np.c_[current, turn],
        translation=np.c_[current, translation],
        lag=np.c_[current, lag],
        wrong=np.c_[current, turn[alt]],
    )
    assert all(np.isfinite(v).all() for v in out.values())
    return out


if __name__ == "__main__":
    from history16 import development, load_forecasts
    from impacthelper16 import candidates

    d, h, _, _ = development()
    r, j, idx, k, *_ = candidates(d, h)
    z = features(d, h, r, j, idx, k)
    scored = r[idx] < len(load_forecasts()[0])
    alone = np.bincount(idx)[idx] == 1
    np.testing.assert_array_equal(z["turn"][alone], z["wrong"][alone])
    for key in ("turn", "translation", "wrong", "lag"):
        np.testing.assert_array_equal(z[key][:, :11], z["current"])
    print({key: v.shape for key, v in z.items()})
    print(
        "scored, lone, changed", scored.sum(), (scored & alone).sum(), (scored & (z["turn"] != z["wrong"]).any(1)).sum()
    )
