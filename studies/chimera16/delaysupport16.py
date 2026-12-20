"""Projected support for a currently hidden focal player.

For each horizon (.5, 1, 1.5 s), hold the focal player's continuation
fixed. For each enemy option, estimate threat by an open incoming torso
ray weighted by current alignment and proximity. A helper's counterangle
is its open-ray fraction over four helper actions, weighted by its own
current alignment and proximity. Keep the best living nonfocal teammate
for each enemy action. Both sides use the SAME enemy action and time.

Team contains separate peak threat and support, averaged over enemy
actions before maximizing over enemies. Actual adds peak supported and
unsupported threat. Wrong permutes the support target among live enemies
before forming these products. A sole enemy remains unchanged. Static
paths do not model future smokes, flashes, awareness or intentional cover.
"""

import numpy as np
from firstrike16 import angles
from history16 import OUT
from social16 import peer_index


def features(d, h, r, j):
    """Return supplementary team (6) and assignment (12) columns."""
    r, j = np.asarray(r), np.asarray(j)
    assert r.ndim == 1 and r.shape == j.shape and len(d) == len(h)
    assert ((r >= 0) & (r < len(d)) & (j >= 0) & (j < 10)).all()
    rows, index = np.unique(r, return_inverse=True)
    x = h[rows, -1]
    live = x[:, :, 5] > 0
    assert live[index, j].all()
    peer = peer_index(live)
    dist, aim = angles(x)
    # Fixed heuristic weights, not learned shooter probabilities.
    weight = (0.25 + 0.5 * aim + 0.25 * np.exp(-dist / 800)).astype(np.float32)
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    team = np.empty((len(r), 6), dtype=np.float32)
    actual = np.empty_like(team)
    wrong = np.empty_like(team)
    for start in range(0, len(r), 4096):
        part = slice(start, start + 4096)
        a = index[part, None]
        q = r[part, None]
        f = j[part, None]
        e = (1 - f // 5) * 5 + np.arange(5)
        incoming = grid[q, e * 5 + f % 5, 0, :, :, 1]
        threat = incoming * (weight[a, e, f] * live[a, e])[:, :, None, None]
        cover = np.zeros_like(threat)
        for delta in range(1, 5):
            helper = f // 5 * 5 + (f + delta) % 5
            valid = live[a, helper] & live[a, e]
            rays = grid[q, helper * 5 + e % 5, 0]
            score = rays.mean(-2, dtype=np.float32) * (weight[a, helper, e] * valid)[:, :, None, None]
            np.maximum(cover, score, out=cover)
        other = peer[a, e] % 5
        shuffled = cover[np.arange(len(q))[:, None], other]

        def peak(z):
            return z.mean(3).max(1)

        team[part] = np.c_[peak(threat), peak(cover)]
        for target, v in ((actual, cover), (wrong, shuffled)):
            target[part] = np.c_[peak(threat * v), peak(threat * (1 - v))]
    out = dict(team=team, actual=np.c_[team, actual], wrong=np.c_[team, wrong])
    assert all(np.isfinite(v).all() and v.min(initial=0) >= 0 and v.max(initial=0) <= 1 for v in out.values())
    return out


if __name__ == "__main__":
    from history16 import development, load_forecasts

    d, h, _, _ = development()
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"] > 0)
    enemies = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    seen = (np.load(OUT / "pastview-local.npz")["possible"][ix, -1] & enemies).any(1)
    live = h[ix, -1, :, 5] > 0
    i, j = np.where(live & ~seen)
    r = ix[i]
    z = features(d, h, r, j)
    counts = live.reshape(-1, 2, 5).sum(2)
    lone = counts[i, j // 5] == 1
    fixed = lone | (counts[i, 1 - j // 5] <= 1)
    np.testing.assert_array_equal(z["actual"][fixed], z["wrong"][fixed])
    assert not z["actual"][lone, 3:9].any()
    np.testing.assert_array_equal(z["actual"][lone, 9:], z["team"][lone, :3])
    for k in ("actual", "wrong"):
        assert (z[k][:, 6:9] <= z[k][:, :3]).all()
        assert (z[k][:, 9:] <= z[k][:, :3]).all()
    scored = r < len(load_forecasts()[0])
    assert scored.sum() == 48153
    print({k: v.shape for k, v in z.items()})
    print(
        "scored, positive threat, positive joint, changed",
        scored.sum(),
        z["team"][scored, :3].any(1).sum(),
        z["actual"][scored, 6:9].any(1).sum(),
        (z["actual"][scored] != z["wrong"][scored]).any(1).sum(),
    )
