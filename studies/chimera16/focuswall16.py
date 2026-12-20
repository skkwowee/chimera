"""Sample locations on an ally's aim segment. No opponent positions or future observations."""

import numpy as np
from forkangle16 import Angles
from history16 import OUT, development
from quietfocus16 import axis
from quietmate16 import features as timing
from quietpeek16 import design
from risknav16 import centers
from sight16 import clear


def eye(x):
    p = x[:, :3].astype(float)
    p[:, 2] += 64 - 18 * x[:, 11]
    return p


def cloud(start, end, smoke):
    scale = np.array([144, 144, 100])
    ray = (end - start[:, None]) / scale
    offset = (smoke - start) / scale
    t = ((ray * offset[:, None]).sum(2) / (ray**2).sum(2).clip(min=1e-8)).clip(0, 1)
    return ((offset[:, None] - ray * t[:, :, None]) ** 2).sum(2) <= 1


def main():
    d, h, _, _ = development()
    r, j, _ = design(d, h)
    m = timing(h, r, j)["near"][:, 0] > 0
    r, j = r[m], j[m]
    mates = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r[:, None], -1, mates] > 0
    a, k = np.where(fire & (h[r[:, None], -1, mates, 5] > 0))
    slot = mates[a, k]
    q = r[a]
    x = h[q, -1, j[a]]
    y = h[q, -1, slot]
    p, b = eye(x), eye(y)
    points = b[:, None] + axis(y)[:, None] * np.arange(100, 2001, 50)[None, :, None]
    delta = points - p[:, None]
    dist = np.linalg.norm(delta, axis=2)
    cosine = ((delta * axis(x)[:, None]).sum(2) / dist.clip(min=1)).clip(-1, 1)
    error = np.rad2deg(np.arccos(cosine))
    legal = (dist >= 100) & (dist <= 2000)
    wall = np.zeros_like(legal)
    for name, ix in d.groupby("map").indices.items():
        take = np.flatnonzero(np.isin(q, ix))
        if not len(take):
            continue
        geo = Angles(name, None)

        def visible(start, geo=geo, take=take):
            return clear(
                geo.scene, np.repeat(start[take], points.shape[1], axis=0), points[take].reshape(-1, 3)
            ).reshape(len(take), -1)

        wall[take] = visible(p) & visible(b)
        del geo
    clouds = centers(d, h)
    smoke = np.zeros_like(legal)
    for idx in range(max(map(len, clouds))):
        use = np.flatnonzero([len(clouds[i]) > idx for i in q])
        if not len(use):
            continue
        center = np.array([clouds[i][idx] for i in q[use]]) + [0, 0, 60]
        smoke[use] |= cloud(p[use], points[use], center) | cloud(b[use], points[use], center)
    flash = np.load(OUT / "pastview-local.npz")["flash"][:, -1]
    ready = (flash[q, j[a]] <= 0) & (flash[q, slot] <= 0)
    masks = dict(raw=legal, wall=legal & wall, utility=legal & wall & ~smoke & ready[:, None], blocked=legal & ~wall)
    result = {}
    for key, mask in masks.items():
        score = mask * np.exp(-error / 10)
        peak = score.max(1)
        v = np.c_[peak, peak * np.exp(-np.linalg.norm(p - b, axis=1) / 500), score.mean(1), mask.mean(1)]
        out = np.zeros((len(r), 4))
        np.maximum.at(out, a, v)
        result[key] = out
    assert (result["wall"] <= result["raw"]).all() and (result["utility"] <= result["wall"]).all()
    np.testing.assert_allclose(result["raw"][:, 0], np.maximum(result["wall"][:, 0], result["blocked"][:, 0]))
    np.savez(OUT / "focuswall-local.npz", r=r, j=j, **result)
    print(len(r), {k: int((v[:, 0] >= np.exp(-1)).sum()) for k, v in result.items()})


if __name__ == "__main__":
    main()
