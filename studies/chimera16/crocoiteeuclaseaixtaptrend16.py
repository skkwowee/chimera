"""Compare pre-shot view trends to post-shot alignment on fixed bearings."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapwide16 import OUT, compare, folds, grid, panel


def main():
    b, d, r, u, v, w, y, base, wall, j, damage, lookup, code, view, (err, valid) = panel(True)
    np.testing.assert_array_equal(((err[:, 17:] <= 15) & valid[:, 17:, None]).any(1), y)
    np.testing.assert_allclose(err[:, 16], base[:, 4].reshape(-1, 2) * 90, atol=0.05)
    block = ~(wall[j, :, u, v] | wall[j, :, u, w]).any(1)
    gap = np.abs(np.diff(base.reshape(len(r), 2, -1), axis=1)[:, 0])
    aim = np.abs(view[j, 2, v, u] - view[j, 2, w, u])
    match = (gap[:, 4] * 90 <= 20) & (gap[:, 7] <= np.log(2)) & (aim <= 30)
    pre = err[:, 0] - err[:, 16]
    still = np.abs(pre).max(1) <= 5
    scopes = dict(
        all=j >= 0,
        blocked=block,
        stable=still,
        matched=match,
        stable_blocked=still & block,
        matched_stable=match & still,
    )
    metrics = {}
    for t in (8, 16, 24, 32):
        metrics["align" + str(t)] = ((err[:, 17 : 17 + t] <= 15) & valid[:, 17 : 17 + t, None]).any(1).astype(float)
    for start, end in [(-16, -8), (-8, 0), (0, 8), (8, 16), (16, 24), (24, 32)]:
        delta = err[:, start + 16 : end + 16] - err[:, start + 17 : end + 17]
        metrics[f"progress{end}"] = (
            delta * (valid[:, start + 16 : end + 16] & valid[:, start + 17 : end + 17])[:, :, None]
        ).sum(1)
    actual = np.stack(list(metrics.values()), 2)
    observed = dict(shooter=actual[:, 0], alternative=actual[:, 1])
    rows = []
    for scope, m in scopes.items():
        if len(np.unique(d.iloc[r[m]].series)) >= 10:
            compare(rows, d, r, m, 0, scope, "observed", observed, [("shooter", "alternative")], list(metrics))
    extras = np.stack([(err[:, a] - err[:, a + 4]) / 30 for a in (0, 4, 8, 12)], 2).reshape(len(base), 4)
    trend = np.c_[base, extras]
    designs = dict(base=base, trend=trend, shot=np.c_[trend, np.tile([1, 0], len(r))])
    for k, tr, te in folds(b, np.array([lookup[c] for c in code[r]])):
        assert not tr[te, j].any()
        weights = np.repeat(tr / np.bincount(r)[r] / 2, 2, axis=1)
        losses = {}
        for name, x in designs.items():
            pen = np.full((len(tr), x.shape[1] + 1), 5.0)
            p = grid(x, y.ravel() * 0.998 + 0.001, weights, pen)[te.repeat(2), np.arange(len(x))].reshape(-1, 2)
            losses[name] = np.c_[((p - y) ** 2).mean(1), np.diff(p - y, axis=1) ** 2]
        for scope, m in scopes.items():
            if len(np.unique(d.iloc[r[m]].series)) >= 10:
                compare(
                    rows,
                    d,
                    r,
                    m,
                    0,
                    scope,
                    k[:-1],
                    losses,
                    [("shot", "trend"), ("trend", "base")],
                    ["brier", "gap_mse"],
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtaptrend.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
