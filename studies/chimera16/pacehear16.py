"""Step emission flags and potential listener exposure for living players.

Each two-column block is oldest to newest inside a second. Wrong and totals
concatenate ally then enemy blocks. Count a source once per half-second,
using its latest recorded step position and radius and interpolating the
listener's XYZ at emission. No occlusion, masking or receipt is inferred.
The alternate listener uses exactly the same source set, so its own steps
may count as allied. The original listener's steps stay excluded. Lone
survivors act as their own control. No message can also mean missing data.
"""

import numpy as np
from history16 import OUT
from social16 import peer_index


def signals(d, h, r, j):
    """Return aligned matrices in input order, including repeated rows."""
    r, j = np.asarray(r), np.asarray(j)
    assert r.ndim == 1 and r.shape == j.shape and len(h) == len(d)
    assert ((r >= 0) & (r < len(d)) & (j >= 0) & (j < 10)).all()
    rows, idx = np.unique(r, return_inverse=True)
    live = h[rows, -1, :, 5] > 0
    assert live[idx, j].all()
    peer = peer_index(live)[idx, j]
    with np.load(OUT / "demosound-local.npz") as data:
        history = data["events"][rows, -4:, :, 1, :]
    events = history[idx, -2:]
    emitted = events[..., 0] > 0
    age = events[..., 1, None] / 32
    assert ((age >= 0) & (age < 1)).all()
    source = np.arange(10)
    enemy = (source // 5 != j[:, None] // 5)[:, None, :]
    ally = ~enemy & (source != j[:, None, None])

    def counts(mask):
        return np.column_stack([(ally & mask).sum(2), (enemy & mask).sum(2)])

    def radius(listener):
        x = h[r, -3:, listener, :3]
        pos = x[:, 1:, None, :] + age * (x[:, :-1, None, :] - x[:, 1:, None, :])
        dist = np.linalg.norm(pos - events[..., 3:6], axis=3)
        return counts(emitted & (dist <= events[..., 2]))

    actual = radius(j)
    out = dict(
        own=history[idx, -2:, j, 0] > 0,
        peer=history[idx, -2:, peer, 0] > 0,
        lag=history[idx, :2, j, 0] > 0,
        ally=actual[:, :2],
        enemy=actual[:, 2:],
        wrong=radius(peer),
        totals=counts(emitted),
    )
    assert (actual <= out["totals"]).all() and (out["wrong"] <= out["totals"]).all()
    np.testing.assert_array_equal(out["totals"][:, :2] + out["totals"][:, 2:] + out["own"], emitted.sum(2))
    return {k: v.astype(float) for k, v in out.items()}


if __name__ == "__main__":
    from history16 import development
    from plantcall16 import features

    d, h, _, _ = development()
    ix, _, _ = features(d, h)
    i, j = np.where(h[ix, -1, :, 5] > 0)
    r = ix[i]
    z = signals(d, h, r, j)
    steps = np.load(OUT / "demosound-local.npz")["events"][r, -4:, j, 1, 0] > 0
    np.testing.assert_array_equal(steps, np.c_[z["lag"], z["own"]])
    np.testing.assert_array_equal(z["peer"].sum(0), z["own"].sum(0))
    actual = np.c_[z["ally"], z["enemy"]]
    lone = np.bincount(i * 2 + j // 5)[i * 2 + j // 5] == 1
    np.testing.assert_array_equal(actual[lone], z["wrong"][lone])
    print({k: v.shape for k, v in z.items()})
    print("alone, changed listener counts", lone.sum(), (actual != z["wrong"]).any(1).sum())
    print("ally and enemy in range, total", actual.sum(0), z["totals"].sum(0))
