"""Time both players' orientations to each living ally's last discharge.

Return only the five pooled convergence features from quietfocus16.shared.
Latest uses cutoff facing, prior uses the final 8 Hz sample strictly before
each ally's last shot, lag goes two samples earlier. Repaired frames use
the previous demo tick. Current positions, crouch and survivor selection
stay fixed, so this is a timing control at cutoff, not a pre-shot forecast.
"""

import numpy as np
from history16 import OUT
from quietfocus16 import axis, closest, dot


def features(h, r, j):
    r, j = np.asarray(r, dtype=int), np.asarray(j, dtype=int)
    assert r.ndim == 1 and r.shape == j.shape and (h[r, -1, j, 5] > 0).all()
    mates = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    with np.load(OUT / "fireclock-local.npz") as z:
        age = z["age"][r[:, None], mates]
        fired = z["counts"][r[:, None], -1, mates] > 0
    np.testing.assert_array_equal(fired, (age >= 0) & (age < 32))
    a, k = np.where(fired & (h[r[:, None], -1, mates, 5] > 0))
    row, focal, ally = r[a], j[a], mates[a, k]
    delay = age[a, k]
    prior = 15 - delay // 8
    assert (((16 - prior) * 8 > delay) & ((16 - prior) * 8 <= delay + 8)).all()
    x = h[row, -1, focal].astype(float)
    y = h[row, -1, ally].astype(float)
    delta = y[:, :3] - x[:, :3]
    delta[:, 2] -= 18 * (y[:, 11] - x[:, 11])
    distance = np.linalg.norm(delta, axis=1)
    near = np.exp(-distance / 500)
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")

    def block(t):
        p = pose[row, t, focal]
        q = pose[row, t, ally]
        assert (p[:, 5] > 0).all() and (q[:, 5] > 0).all()
        u, v = axis(p.astype(float)), axis(q.astype(float))
        gap = closest(delta, u, v)
        common = np.exp(-gap / 100)
        cosine = dot(u, v).clip(-1, 1)
        values = np.c_[
            common,
            common * near,
            common * (1 - cosine**2),
            near * (1 + cosine) / 2,
            np.exp(-gap / 40) * (gap < distance * 0.5),
        ]
        out = np.zeros((len(r), 5), np.float32)
        np.maximum.at(out, a, values)
        assert np.isfinite(out).all()
        return out

    return dict(prior=block(prior), latest=block(16), lag=block(prior - 2))


if __name__ == "__main__":
    from focusrace16 import design, timing
    from history16 import development, load_forecasts
    from quietfocus16 import features as current

    d, h, _, _ = development()
    r, j, _ = design(d, h)
    active = timing(h, r, j)["near"][:, 0] > 0
    r, j = r[active], j[active]
    z = features(h, r, j)
    expected = current(h, r, j)
    np.testing.assert_array_equal(z["latest"], expected["shared"][:, 5:])
    assert (expected["base"][:, 0] > 0).all()
    scored = r < len(load_forecasts()[0])
    print({k: v.shape for k, v in z.items()})
    print("scored, prior changed", scored.sum(), (z["latest"][scored] != z["prior"][scored]).any(1).sum())
