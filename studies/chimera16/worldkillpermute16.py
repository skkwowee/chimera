"""Within-attacker role permutations at +8 and +16. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldkillinfluence16 import OUT, main, select, trigger, wrap


def permute(records, delay, split, use, truth, role, i, j, p, active, result, branches, *, match=None):
    u = role // 4
    key = role * 10 + i
    if match is not None:
        scope, stratum, series = match
        key = np.unique(np.c_[key, stratum], axis=0, return_inverse=True)[1].reshape(-1)
        pooled = np.bincount(key, weights=p)[key] / np.bincount(key)[key]
        np.testing.assert_allclose(np.bincount(key, weights=p), np.bincount(key, weights=pooled))
        g = np.unique(series[use], return_inverse=True)[1]
        counts = np.bincount(g)
        samples = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
    idx = np.flatnonzero(use[u])
    order = idx[np.argsort(key[idx] * 10 + j[idx])]
    start = np.flatnonzero(np.r_[True, np.diff(key[order]) != 0])
    size = np.diff(np.r_[start, len(order)])
    blocks = []
    movable = np.zeros(len(u), bool)
    for width in np.unique(size):
        group = order[start[size == width, None] + np.arange(width)]
        assert (key[group] == key[group[:, :1]]).all()
        if width > 1:
            blocks.append(group)
            movable[group[active[group].any(1) & ~active[group].all(1)]] = True
    rng = np.random.default_rng(20261228)
    values = {name: [] for name in branches}
    changed = []
    # Random permutations include identity. Preserve the entire attacker and role mass.
    for draw in range(512):
        alt = np.arange(len(u))
        for block in blocks:
            alt[block] = np.take_along_axis(block, rng.random(block.shape).argsort(1), axis=1)
        if draw == 0:
            np.testing.assert_array_equal(np.sort(alt), np.arange(len(u)))
            np.testing.assert_array_equal(key, key[alt])
        changed.append(len(np.unique(u[active != active[alt]])))
        for name, (residual, branch) in branches.items():
            estimate = residual + np.bincount(u, weights=p[alt] * branch)
            assert ((estimate >= 0) & (estimate <= 1)).all()
            values[name].append(np.mean((truth[use] - estimate[use]) ** 2))
    for name, loss in values.items():
        actual = np.mean((truth[use] - result[name][use]) ** 2)
        lo, hi = np.quantile(loss, [0.025, 0.975])
        row = dict(
            delay=delay,
            split=split,
            model=name,
            reads=use.sum(),
            movable=len(np.unique(u[movable])),
            mean_changed=np.mean(changed),
            draws=len(loss),
            actual=actual,
            mean=np.mean(loss),
            low=lo,
            high=hi,
            no_worse=sum(x <= actual for x in loss),
        )
        if match is not None:
            residual, branch = branches[name]
            pred = residual + np.bincount(u, weights=pooled * branch)
            diff = (truth[use] - result[name][use]) ** 2 - (truth[use] - pred[use]) ** 2
            total = np.bincount(g, weights=diff)
            left, right = np.quantile(total[samples].sum(1) / counts[samples].sum(1), [0.025, 0.975])
            row.update(
                scope=scope,
                series=len(counts),
                pooled=actual - diff.mean(),
                delta=diff.mean(),
                series_low=left,
                series_high=right,
                shifted=int((abs(pred[use] - result[name][use]) > 1e-6).sum()),
            )
        records.append(row)
        print(row, flush=True)


if __name__ == "__main__":
    records = []
    for delay, name in [(8, "worldkillearlyvalue16"), (16, "worldkillpermute16")]:
        fn = partial(wrap, records=[], audit=partial(permute, records, delay))
        main(
            partial(
                trigger,
                landmark=partial(select, delay=delay, extension=fn, with_middle=True, with_past=True),
                output=name,
            ),
            edges=True,
        )
    pd.DataFrame(records).to_csv(OUT / "worldkillpermute16_draws.csv", index=False, float_format="%.10f")
