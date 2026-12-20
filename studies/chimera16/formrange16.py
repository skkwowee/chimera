"""Decompose the bounded aiming-ray coverage statistic into spacing and facing."""

import numpy as np
from history16 import OUT
from quietfocus16 import axis


def features(h, r, j):
    mates = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r[:, None], -1, mates] > 0
    i, k = np.where(fire & (h[r[:, None], -1, mates, 5] > 0))
    slot = mates[i, k]
    x = h[r[i], -1, j[i]]
    y = h[r[i], -1, slot]
    delta = y[:, :3].astype(float) - x[:, :3]
    delta[:, 2] -= 18 * (y[:, 11] - x[:, 11])
    dist2 = (delta**2).sum(1)
    forward = (delta * axis(y)).sum(1)

    def pool(v):
        best = np.zeros(len(r))
        np.maximum.at(best, i, v)
        return best

    def fraction(limit, projection):
        q = np.arange(100, limit + 1, 50)
        sq = dist2[:, None] + q * q + 2 * q * projection[:, None]
        return ((sq >= 100**2) & (sq <= limit**2)).mean(1)

    out = {}
    for length in (1000, 1500, 2000, 3000, 4000):
        out["ray" + str(length)] = pool(fraction(length, forward))
        out["side" + str(length)] = pool(fraction(length, np.zeros_like(forward)))
    out["opposite"] = pool(fraction(2000, -forward))
    out["nearest"] = pool(np.exp(-np.sqrt(dist2) / 1000))
    # Average over a uniform spherical direction, conditional on pair distance.
    q = np.arange(100, 2001, 50)
    center = dist2[:, None] + q * q
    width = 2 * q * np.sqrt(dist2[:, None]).clip(min=1e-8)
    out["isotropic"] = pool(
        (((2000**2 - center) / width).clip(-1, 1) - ((100**2 - center) / width).clip(-1, 1)).mean(1) / 2
    )
    assert all(((v >= 0) & (v <= 1)).all() for v in out.values())
    return out


if __name__ == "__main__":
    from history16 import development

    z = np.load(OUT / "focuswall-local.npz")
    x = features(development()[1], z["r"], z["j"])
    np.testing.assert_allclose(x["ray2000"], z["raw"][:, 3])
    print({k: v.mean() for k, v in x.items()})
