"""Nested conditional lethality of the first helper hit. Development spectator only."""

from functools import partial

import numpy as np
import pandas as pd
from worldassistvalue16 import OUT, main, study, train, value
from worldpreaim16 import fit


def evaluate(d, u, i, z, y, x, win, series, ids, w, count, sample, transition, summary):
    n = len(d)
    fatal = d.helper_fatal.to_numpy()
    hit = y < 10
    assert not (fatal & ~hit).any()
    event = hit.astype(int) + fatal.astype(int)
    chosen = i == y[u]
    assert chosen.sum() == hit.sum() == 984

    def predict(mask, fold):
        p = transition(mask, fold)
        base = summary(p, mask)
        edge = mask[u]
        r = u[edge]
        idx = (np.cumsum(mask) - 1)[r]
        masks = []
        for f in np.unique(fold[mask]):
            test = fold[r] == f
            tr = chosen[edge] & ~np.isin(series[r], series[r[test]])
            masks.append((tr, test))
        prob = p[idx, i[edge]]
        np.testing.assert_allclose(np.bincount(idx, weights=prob), base[:, 0], atol=1e-9)
        cols = []
        for design in [z[edge][:, [0, 3]], z[edge]]:
            cond = fit(design, fatal[r], fold[r], series[r], masks=masks)
            cols.append(np.bincount(idx, weights=prob * cond))
        assert (np.column_stack(cols) <= base[:, [0]] + 1e-9).all()
        return np.column_stack([base, *cols])

    names = ["direct", "aux", "hit", "health", "lethal", "combined"]
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        outer = predict(np.ones(n, bool), fold)
        pred = np.full((n, len(names)), np.nan)
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(series, series[te])
            assert not (tr & te).any()
            p = np.zeros_like(outer)
            p[tr] = predict(tr, ids % 3)
            p[te] = outer[te]
            for j, extra in enumerate([np.zeros(n), p[:, 3], p[:, 4]]):
                scores = train(x, np.c_[p[:, :3], extra], win, event, tr, te)
                if j == 0:
                    pred[te, :2] = scores[:, :2]
                else:
                    np.testing.assert_allclose(pred[te, :2], scores[:, :2], atol=1e-6)
                pred[te, 2 + j] = scores[:, 2]
                if j == 2:
                    pred[te, 5] = scores[:, 3]
        assert np.isfinite(pred).all()
        loss = (pred - win[:, None]) ** 2
        for j, k in [(0, 0), (1, 0), (2, 0), (3, 2), (4, 2), (4, 3), (4, 0), (4, 1), (5, 1), (5, 4)]:
            diff = loss[:, j] - loss[:, k]
            sums = np.bincount(ids, weights=w * diff)
            lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=names[j],
                    ref=names[k],
                    injuries=n,
                    rounds=round(w.sum()),
                    fatal=fatal.sum(),
                    other_death=d.other_death.sum(),
                    brier=np.average(loss[:, j], weights=w),
                    delta=np.average(diff, weights=w),
                    low=lo,
                    high=hi,
                    expected=np.average(pred[:, j], weights=w),
                    observed=np.average(win, weights=w),
                    health_kill_brier=np.mean((outer[:, 3] - fatal) ** 2),
                    full_kill_brier=np.mean((outer[:, 4] - fatal) ** 2),
                    predicted_kills=outer[:, 4].sum(),
                )
            )
        print(split, rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldassistlethal16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=partial(study, value=partial(value, extension=evaluate)), motion=True)
