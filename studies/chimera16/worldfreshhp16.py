"""Refresh all HP at first damage, separating injury from recent gun exposure. Development only."""

from functools import partial

import numpy as np
from worldvictimcue16 import OUT, aggregate, audit, main, run, score


def refresh(d, delay, lag, x):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    delta = np.zeros_like(x[:, :, 5], dtype=float)
    for j, (idx, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [idx, idx + 1])
        _, tick, _, v, _, kind, hp = log[lo:hi].T
        dt = tick - (t + delay[j])
        use = (dt <= 0) & (dt > -lag[j]) & (kind == 0) & (hp > 0) & (v >= 0) & (v < 10)
        np.add.at(delta[j], v[use], hp[use])
    assert not delta[lag == 0].any()
    updated = x[:, :, 5] - delta
    print(
        "refreshed cases/slots, invalid",
        delta.any(1).sum(),
        (delta > 0).sum(),
        ((updated <= 0) & (x[:, :, 5] > 0)).sum(),
        flush=True,
    )
    assert np.array_equal(updated > 0, x[:, :, 5] > 0)
    return updated / 100


def configure(d, delay, lag, x, r, bank, u, v, z, context, kind, role, inputs):
    n = len(d)
    row = np.arange(n)
    live = x[:, :, 5] > 0
    b = (kind == 0).argmax(1)
    who = (kind == 1).argmax(1)
    rr, i = np.where(live & (kind == 2))
    np.testing.assert_array_equal(r, rr)
    fresh = refresh(d, delay, lag, x)
    assert (fresh[row, b][lag > 0] < x[row, b, 5][lag > 0] / 100).all()

    def rebuild(health):
        c = context.copy()
        c[:, 4] = np.where((kind == 1) | (kind == 2), health, 0).sum(1)
        c[:, 9] = np.where((kind == 0) | (kind == 3), health, 0).sum(1)
        c[:, -3] = health[row, b]
        c[:, -2] = health[row, who]
        candidates = bank["aim"].copy()
        candidates[:, 3] = health[r, i]
        candidates[:, 4] = health[r, b[r]]
        victims = z.copy()
        victims[:, 4] = health[u, v]
        return np.c_[c, aggregate(candidates[:, 1:], r, n), aggregate(victims[:, 1:], u, n)]

    original = np.c_[context, aggregate(bank["aim"][:, 1:], r, n), aggregate(z[:, 1:], u, n)]
    np.testing.assert_allclose(rebuild(x[:, :, 5].astype(float) / 100), original, atol=1e-6)
    base = rebuild(fresh)
    reduced = role[:, 1] - role[:, 0]
    designs = dict(
        original=original,
        updated=base,
        small=np.c_[base, 0.25 * reduced],
        shrink=np.c_[base, 0.25 * role.reshape(n, -1)],
        wide=np.c_[base, role.reshape(n, -1)],
    )

    def update(name):
        new = inputs[name].copy()
        new[:, 4] = fresh[u, v]
        return new

    mats = dict(
        fire=inputs["fire"], full=inputs["full"], corrected=update("fire"), recent=update("full"), swap=update("swap")
    )
    refs = dict(fire="fire", full="fire", corrected="fire", recent="corrected", swap="recent")
    comparisons = [
        ("full", "direct"),
        ("recent", "direct"),
        ("recent", "full"),
        ("recent", "corrected"),
        ("swap", "recent"),
    ]
    return designs, mats, refs, comparisons, "worldfreshhp16"


if __name__ == "__main__":
    main(extension=partial(run, audit=partial(score, audit=partial(audit, configure=configure))), with_state=True)
