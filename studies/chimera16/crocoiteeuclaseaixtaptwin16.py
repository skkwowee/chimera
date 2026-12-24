"""Compare actual shooter and simultaneous non-shooting enemy at matched geometry."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapwide16 import OUT, compare, folds, grid, panel


def main():
    b, d, r, u, v, w, align, base, wall, j, damage, lookup, code, view, (err, valid) = panel(True)
    z = base.reshape(len(r), 2, -1)
    drift = err[:, 8] - err[:, 16]
    change = err[:, 16:17] - err[:, 17:]

    def turn(n):
        return ((change[:, :n] >= 20) & valid[:, 17 : 17 + n, None]).any(1)

    y = np.stack([turn(8), turn(32), align], axis=2).astype(float)
    labels = ["early", "turn", "align"]
    delta = np.abs(z[:, 0] - z[:, 1])
    diff = np.c_[delta[:, 4] * 90 / 20, delta[:, 7] / 0.35, np.abs(drift[:, 0] - drift[:, 1]) / 10]
    cost = (diff**2).sum(1)

    def pick(mask):
        order = j[mask][np.argsort(cost[mask], kind="stable")]
        ids = np.unique(np.c_[r[order], u[order]], axis=0, return_index=True)[1]
        return np.isin(j, order[ids])

    similar = (delta[:, 9] == 0) & (diff.max(1) <= 1)
    groups = dict(
        nearest=pick(delta[:, 9] == 0), matched=pick(similar), clean=pick(similar & ~damage & (delta[:, 11] == 0))
    )
    rows = []
    for scope, m in groups.items():
        print(scope, m.sum(), y[m].sum(0), flush=True)
        compare(rows, d, r, m, 32, scope, "paired", dict(shot=y[:, 0], other=y[:, 1]), [("shot", "other")], labels)
    shooter = np.tile([1.0, 0.0], len(j))
    f = np.random.default_rng(19).integers(0, 2, len(j))
    geom = np.c_[base, drift.ravel() / 30]
    for k, tr, te in folds(b, np.array([lookup[c] for c in code[r]])):
        assert not tr[te, j].any()
        weights = np.repeat(tr / np.bincount(r)[r] / 2, 2, axis=1)
        losses = {}
        for name, x in dict(base=geom, shot=np.c_[geom, shooter], random=np.c_[geom, np.c_[f, 1 - f].ravel()]).items():
            pen = np.full((len(tr), x.shape[1] + 1), 5.0)
            p = np.stack(
                [
                    grid(x, label * 0.998 + 0.001, weights, pen)[te.repeat(2), np.arange(len(x))]
                    for label in y.reshape(-1, 3).T
                ],
                1,
            ).reshape(y.shape)
            losses[name] = ((p - y) ** 2).mean(1)
        for scope, m in groups.items():
            compare(rows, d, r, m, 32, scope, k[:-1], losses, [("shot", "base"), ("shot", "random")], labels)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtaptwin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
