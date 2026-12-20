"""Relative positions of quiet players and living allies firing in the last 32 ticks.

Supplemental blocks only. Spacing uses four distance scales and vertical gap.
Other blocks measure facing toward focal, distance-weighted facing, transverse
offset, proximity to forward ray and focal motion along that view. Pool maxima
over firing allies. Earlier and rotated hold positions fixed. Wrongslot moves
the fire flag to the next living nonfocal teammate. No line-of-sight claim.
"""

import numpy as np
from history16 import OUT
from quietfocus16 import axis, dot


def features(h, r, j):
    r, j = np.asarray(r, int), np.asarray(j, int)
    assert r.ndim == 1 and r.shape == j.shape and (h[r, -1, j, 5] > 0).all()
    mates = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    live = h[r[:, None], -1, mates, 5] > 0
    fired = np.load(OUT / "fireclock-local.npz")["counts"][r[:, None], -1, mates] > 0
    a, k = np.where(live & fired)
    alt = k.copy()
    for shift in (3, 2, 1):
        cand = (k + shift) % 4
        alt = np.where(live[a, cand], cand, alt)
    slot, other = mates[a, k], mates[a, alt]
    assert np.array_equal(slot == other, live[a].sum(1) == 1)
    assert len(np.unique(a * 10 + other)) == len(a)
    focal = h[r[a], -1, j[a]].astype(float)
    ally = h[r[a], -1, slot].astype(float)
    previous = h[r[a], -2, slot].astype(float)
    rotated = h[r[a], -1, other].astype(float)
    move = focal[:, :3] - h[r[a], -2, j[a], :3]
    move /= np.linalg.norm(move, axis=1)[:, None] + 50

    def offset(x):
        delta = focal[:, :3] - x[:, :3]
        delta[:, 2] -= 18 * (focal[:, 11] - x[:, 11])
        return delta

    def peak(*values):
        out = np.zeros((len(r), 5), dtype=np.float32)
        np.maximum.at(out, a, np.column_stack(values))
        return out

    def block(pos, view):
        delta = offset(pos)
        distance = np.linalg.norm(delta, axis=1)
        near = np.exp(-distance / 500)
        unit = axis(view)
        along = dot(delta, unit)
        cosine = (along / distance.clip(min=1e-6)).clip(-1, 1)
        facing = (1 + cosine) / 2
        gap = np.linalg.norm(delta - along.clip(min=0)[:, None] * unit, axis=1)
        return peak(facing, near * facing, near * (1 - cosine**2), np.exp(-gap / 200), near * (1 + dot(move, unit)) / 2)

    delta = offset(ally)
    dist = np.linalg.norm(delta, axis=1)
    out = dict(
        spacing=peak(*(np.exp(-dist / s) for s in (125, 250, 500, 1000)), np.exp(-abs(delta[:, 2]) / 80)),
        facing=block(ally, ally),
        earlier=block(ally, previous),
        rotated=block(ally, rotated),
        wrongslot=block(rotated, rotated),
    )
    assert all(np.isfinite(v).all() and ((v >= 0) & (v <= 1)).all() for v in out.values())
    return out


if __name__ == "__main__":
    from history16 import development, load_forecasts

    h = development()[1]
    z = np.load(OUT / "focuswall-local.npz")
    r, j = z["r"], z["j"]
    x = features(h, r, j)
    assert (x["spacing"][:, 2] > 0).all()
    solo = (h[r, -1, :, 5] > 0).reshape(len(r), 2, 5).sum(2)[np.arange(len(r)), j // 5] == 2
    for key in ("rotated", "wrongslot"):
        np.testing.assert_array_equal(x[key][solo], x["facing"][solo])
    scored = r < len(load_forecasts()[0])
    print(len(r), scored.sum(), solo.sum(), {k: (v[scored] != x["facing"][scored]).any(1).sum() for k, v in x.items()})
