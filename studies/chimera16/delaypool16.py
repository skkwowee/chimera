"""Aggregate competing firearm risk over players outside potential enemy sight.

Availability records eligible T/CT counts, eligible carrier flag and eligible
territory sums. Risk features are separate, so unused folds remain zero.
Each pair of columns is early then delayed, using fixed scales for rare
probabilities. Team holds side sums then maxima. Assignment features append
carrier and side sums weighted by marginal territory centered within eligible
teammates. Rotation cannot transfer risk to a visible or dead player.
"""

import numpy as np
from history16 import OUT
from social16 import peer_index


def context(d, h, ix, eligible):
    """Return availability and an aggregator for aligned (rows,10,2) risks."""
    ix = np.asarray(ix)
    eligible = np.asarray(eligible)
    n = len(ix)
    assert len(d) == len(h) and ix.ndim == 1 and eligible.shape == (n, 10)
    assert eligible.dtype == bool
    live = h[ix, -1, :, 5] > 0
    assert not (eligible & ~live).any()
    peers = peer_index(eligible)
    row = np.arange(n)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0]
    carrier = inv.argmax(1)
    assert (inv.sum(1) == 1).all() and live[row, carrier].all()
    mask = eligible.reshape(n, 2, 5)
    count = mask.sum(2)
    m = np.load(OUT / "territorycheck-local.npz")["marginal"][ix].astype(float).reshape(n, 2, 5)
    share = (m * mask).sum(2)
    avg = share / count.clip(min=1)
    weight = ((m - avg[:, :, None]) * mask).reshape(n, 10, 1)
    avail = np.c_[count, eligible[row, carrier], share * 5]
    assert np.isfinite(avail).all()

    def pool(p):
        p = np.asarray(p, dtype=float)
        assert p.shape == (n, 10, 2) and np.isfinite(p).all() and not p[~eligible].any()
        scaled = p * np.array([12.0, 5.0])
        side = scaled.reshape(n, 2, 5, 2)
        team = np.c_[side.sum(2).reshape(n, 4), side.max(2).reshape(n, 4)]

        def assign(v):
            ownership = (v * weight).reshape(n, 2, 5, 2).sum(2).reshape(n, 4)
            return np.c_[team, 2 * v[row, carrier], 10 * ownership]

        actual = assign(scaled)
        wrong = assign(scaled[row[:, None], peers])
        return dict(team=team, actual=actual, wrong=wrong, early=actual[:, ::2], late=actual[:, 1::2])

    return avail, pool


if __name__ == "__main__":
    from history16 import development, load_forecasts

    d, h, _, _ = development()
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"] > 0)
    enemies = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    seen = (np.load(OUT / "pastview-local.npz")["possible"][ix, -1] & enemies).any(1)
    eligible = (h[ix, -1, :, 5] > 0) & ~seen
    use = ix < len(load_forecasts()[0])
    avail, pool = context(d, h, ix, eligible)
    print("availability", avail.shape)
    uniform = pool(np.repeat(eligible[:, :, None], 2, axis=2) * 0.1)
    np.testing.assert_allclose(uniform["actual"][:, 10:], 0, atol=1e-12)
    np.testing.assert_array_equal(uniform["actual"], uniform["wrong"])
    for split in ("teams", "maps"):
        with np.load(OUT / f"delayrisk-{split}-local.npz") as cache:
            i, j = np.where(eligible & use[:, None])
            np.testing.assert_array_equal(ix[i], cache["r"])
            np.testing.assert_array_equal(j, cache["j"])
            p = np.zeros((len(ix), 10, 2))
            p[i, j] = cache["long"][:, 1:]
        out = pool(p)
        for v in out.values():
            assert not v[~use].any() and np.isfinite(v).all()
        for k in ("actual", "wrong"):
            np.testing.assert_array_equal(out[k][:, :8], out["team"])
        np.testing.assert_array_equal(np.stack([out["early"], out["late"]], 2).reshape(len(ix), 14), out["actual"])
        print(split, len(i), "eligible", sum((out["actual"] != out["wrong"]).any(1)), "changed")
        print({k: v.shape for k, v in out.items()})
