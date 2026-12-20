"""Ownership controls for formrange16 ray2000 on focuswall quiet slots.

Actual, rotate, wrong and prior take the maximum over firing living allies.
Uniform is the average over every living nonfocal ally regardless of firing.
Orientation controls retain current eye positions including crouch offsets.
This range statistic cannot establish shared targets or unobstructed sight.
"""

import numpy as np
from history16 import OUT
from quietfocus16 import axis


def features(h, r, j):
    r, j = np.asarray(r, int), np.asarray(j, int)
    assert r.ndim == 1 and r.shape == j.shape and (h[r, -1, j, 5] > 0).all()
    mates = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    live = h[r[:, None], -1, mates, 5] > 0
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r[:, None], -1, mates] > 0
    assert (fire & live).any(1).all()
    i, k = np.where(live)
    firing = fire[i, k]
    alt = k.copy()
    for shift in (3, 2, 1):
        other = (k + shift) % 4
        alt = np.where(live[i, other], other, alt)
    assert np.array_equal(np.sort(4 * i + alt), 4 * i + k)
    slot = mates[i, k]
    x = h[r[i], -1, j[i]]
    y = h[r[i], -1, slot]
    delta = y[:, :3].astype(float) - x[:, :3]
    delta[:, 2] -= 18 * (y[:, 11] - x[:, 11])
    dist2 = (delta**2).sum(1)
    q = np.arange(100, 2001, 50)

    def fraction(view):
        forward = (delta * axis(view)).sum(1)
        sq = dist2[:, None] + q * q + 2 * q * forward[:, None]
        return ((sq >= 100**2) & (sq <= 2000**2)).mean(1)

    def peak(values):
        result = np.zeros(len(r))
        np.maximum.at(result, i[firing], values[firing])
        return result

    actual = fraction(y)
    moved = np.zeros_like(live, dtype=float)
    moved[i, k] = actual
    out = dict(
        actual=peak(actual),
        rotate=peak(fraction(h[r[i], -1, mates[i, alt]])),
        wrong=peak(moved[i, alt]),
        uniform=moved.sum(1) / live.sum(1),
        prior=peak(fraction(h[r[i], -2, slot])),
    )
    assert all(v.shape == r.shape and ((v >= 0) & (v <= 1)).all() for v in out.values())
    return out


if __name__ == "__main__":
    from formrange16 import features as reference
    from history16 import development

    h = development()[1]
    z = np.load(OUT / "focuswall-local.npz")
    r, j = z["r"], z["j"]
    f = features(h, r, j)
    np.testing.assert_array_equal(f["actual"], reference(h, r, j)["ray2000"])
    np.testing.assert_allclose(f["actual"], z["raw"][:, 3])
    solo = (h[r, -1, :, 5] > 0).reshape(len(r), 2, 5).sum(2)[np.arange(len(r)), j // 5] == 2
    for key in ("rotate", "wrong", "uniform"):
        np.testing.assert_array_equal(f["actual"][solo], f[key][solo])
    print(len(r), solo.sum(), {k: (v != f["actual"]).sum() for k, v in f.items()})
