"""Forecast original shooter finish time and the next teammate return. Development only."""

from functools import partial

import numpy as np
from worldinjuryhelperfactor16 import data, evaluate, fit, joint, run


def finishes(d, z, ix, a, b, t, log, hits, trade):
    n = len(d)
    at = hits["injured_death"]
    finish = np.zeros(n, bool)
    for q in np.flatnonzero((at <= 63) & (at < hits["shooter_death"])):
        key = z["r"][ix[q]]
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, src, dst, _, kind, _ = log[lo:hi].T
        pos = np.flatnonzero((tick == t[q] + at[q]) & (kind == 1))
        finish[q] = len(pos) == 1 and src[pos[0]] == a[q] and dst[pos[0]] == b[q]
    assert finish[trade].all()
    return finish


def clock(d, z, ix, a, b, t, log, hits, trade):
    n = len(d)
    at = hits["injured_death"]
    finish = finishes(d, z, ix, a, b, t, log, hits, trade)
    slot = np.where(finish, np.searchsorted([16, 32], at, side="right"), 3)
    print("finish bins", np.bincount(slot), "trade bins", np.bincount(slot[trade]))

    def forecast(bank, full, u, i, actor, weights, masks, ids, wt):
        base = bank["choice"]
        pf = fit(base, finish, None, ids, masks=masks, sample_weight=wt)

        # Conditional hazards for time given an eligible finish. At inference
        # all rows receive every time forecast regardless of observed outcomes.
        def hazard(j):
            return fit(
                base,
                slot == j,
                None,
                ids,
                masks=[(tr & finish & (slot >= j), te) for tr, te in masks],
                sample_weight=wt,
            )

        early, mid = hazard(0), hazard(1)
        time = np.c_[early, (1 - early) * mid, (1 - early) * (1 - mid)]
        np.testing.assert_allclose(time.sum(1), 1)
        pooled = np.zeros_like(time)
        for tr, te in masks:
            use = tr & finish
            pooled[te] = np.bincount(slot[use], weights=wt[use], minlength=3) / wt[use].sum()

        def outcome(group, features):
            return joint(features, u, i, actor, weights(group))[:, :10]

        paths = np.stack([outcome(slot == j, full) for j in range(3)], axis=1)

        def combine(p):
            return pf[:, None] * (paths * p[:, :, None]).sum(1)

        allrows = np.ones(n, bool)
        # Share helper slopes across windows, fitting only a time-specific intercept.
        # Predict every hypothetical window on each held series.
        shared = []
        for h in range(3):
            expanded = np.r_[np.where(finish[u])[0], np.arange(len(u))]
            group = np.r_[u[finish[u]], n + u]
            window = np.r_[slot[u[finish[u]]], np.full(len(u), h)]
            features = np.c_[full[expanded], np.eye(3)[window, 1:]]
            blocks = [(np.r_[w, np.zeros(n)], np.r_[np.zeros(n, bool), te]) for w, te in weights(finish)]
            labels = np.r_[actor, np.full(n, 10)]
            # The joint fitter checks normalization on all rows, including training copies.
            blocks = [(w, np.r_[te[n:], te[n:]]) for w, te in blocks]
            shared.append(joint(features, group, i[expanded], labels, blocks)[n:, :10])
        shared = np.stack(shared, axis=1)
        return dict(
            shared=pf[:, None] * (time[:, :, None] * shared).sum(1),
            timed=combine(time),
            pooled=combine(pooled),
            untimed=pf[:, None] * outcome(finish, full),
            direct=outcome(allrows, full),
            matched=outcome(allrows, np.c_[full, base[u, 1:]]),
        )

    return forecast


if __name__ == "__main__":
    data(extension=partial(evaluate, extension=partial(run, clock=clock), with_log="helpers"))
