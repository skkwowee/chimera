"""Pool ten preplant pace forecasts without using labels or fitting scalers.

Team columns are T surge/brake, CT surge/brake and their clock interactions.
Assignments append carrier pace then side sums weighted by centered marginal
territory and centered nearest-live-enemy proximity. Center within living
teammates so a side with constant pace contributes zero weighted contrast.
Fixed units avoid estimating scales from held rows. Missing outer rows with
all forecasts zero remain zero. A lone survivor is their own cyclic control.
"""

import numpy as np
from history16 import OUT
from social16 import peer_index


def context(d, h, ix):
    ix = np.asarray(ix)
    n = len(ix)
    assert len(h) == len(d) and ix.ndim == 1
    x = h[ix, -1]
    live = x[:, :, 5] > 0
    peers = peer_index(live)
    row = np.arange(n)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0]
    carrier = inv.argmax(1)
    assert (inv.sum(1) == 1).all() and live[row, carrier].all()
    clock = (d.seconds.to_numpy()[ix, None] - 60) / 40
    share = np.load(OUT / "territorycheck-local.npz")["marginal"][ix]
    delta = x[:, :5, None, :3] - x[:, None, 5:, :3]
    valid = live[:, :5, None] & live[:, None, 5:]
    distance = np.where(valid, np.linalg.norm(delta, axis=3), np.inf)
    proximity = np.exp(-np.c_[distance.min(2), distance.min(1)] / 700)
    mask = live.reshape(n, 2, 5)

    def center(v):
        a = v.astype(float).reshape(n, 2, 5) * mask
        avg = a.sum(2, keepdims=True) / mask.sum(2, keepdims=True).clip(min=1)
        return ((a - avg) * mask).reshape(n, 10, 1)

    territory = center(share) * 30
    close = center(proximity) * 10

    def totals(p):
        return p.reshape(n, 2, 5, 2).sum(2).reshape(n, 4)

    def pool(p):
        p = np.asarray(p, dtype=float)
        assert p.shape == (n, 10, 2) and np.isfinite(p).all() and not p[~live].any()
        total = totals(p)
        team = np.c_[total, total * clock]

        def assign(v):
            return np.c_[team, 3 * v[row, carrier], totals(v * territory), totals(v * close)]

        return dict(team=team, actual=assign(p), wrong=assign(p[row[:, None], peers]))

    return pool


if __name__ == "__main__":
    from history16 import development
    from plantcall16 import features

    d, h, _, _ = development()
    ix, _, _ = features(d, h)
    pool = context(d, h, ix)
    live = h[ix, -1, :, 5] > 0
    constant = pool(np.repeat(live[:, :, None], 2, axis=2))
    np.testing.assert_allclose(constant["actual"][:, 10:], 0, atol=1e-12)
    np.testing.assert_allclose(constant["actual"], constant["wrong"])
    with np.load(OUT / "paceall-teams-local.npz") as z:
        r, j = z["r"], z["j"]
        i = ix.searchsorted(r)
        np.testing.assert_array_equal(ix[i], r)
        p = np.zeros((len(ix), 10, 2))
        p[i, j] = z["recent"]
    out = pool(p)
    use = p.any((1, 2))
    assert use.sum() == 5831
    for name, v in out.items():
        assert not v[~use].any() and np.isfinite(v).all()
        np.testing.assert_array_equal(v[:, :8], out["team"])
        print(name, v.shape, v[use].std(0).round(3))
    print("changed", (out["actual"] != out["wrong"]).any(1).sum())
