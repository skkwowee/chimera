"""Incremental value of a second predicted return at an initial kill. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldassistvalue16 import train
from worldreturnchain16 import OUT, joint, main, study


def winner(d, k, now, u, i, g, b, z, path, y, second, ids, sample, *, extension=None):
    n = len(d)
    series = d.series.to_numpy()
    win = (d.win.to_numpy() == (k >= 5)).astype(float)
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    w = 1 / np.bincount(rounds)[rounds]
    side = np.arange(10) // 5 != k[:, None] // 5
    live = now[:, :, 5] > 0
    state = [k >= 5, (d.kill_tick - d.round_start).to_numpy() / 6400]
    for team in (side, ~side):
        use = team & live
        state.extend(
            [use.sum(1)] + [(use * now[:, :, j]).sum(1) / s for j, s in [(5, 100), (6, 100), (7, 5000), (14, 3)]]
        )
    balance = state[2] - state[7]

    def pool(index, features):
        sums = np.zeros((n, features.shape[1]))
        mx = np.zeros_like(sums)
        np.add.at(sums, index, features)
        np.maximum.at(mx, index, features)
        return np.c_[mx, sums / np.bincount(index, minlength=n).clip(1)[:, None]]

    x = np.c_[np.column_stack(state), pool(u, path), pool(u[g], z[:, path.shape[1] :])]
    event = (y < 10).astype(int) + (second < 10)
    assert (event == 2).sum() == 551
    if extension is not None:
        return extension(d, x, event, win, series, ids, sample, w)

    def predict(mask, fold):
        keep = mask[u]
        edge = keep[g]
        rows = np.cumsum(mask) - 1
        candidates = np.cumsum(keep) - 1
        first = joint(path[keep], rows[u[keep]], i[keep], y[mask], series[mask], fold[mask])
        obs = (y[u[keep]] == i[keep]).astype(float)
        cond = joint(
            z[edge], candidates[g[edge]], b[edge], second[u[keep]], series[u[keep]], fold[u[keep]], sample_weight=obs
        )
        r = rows[u[keep]]
        chain = np.bincount(r, weights=first[r, i[keep]] * (1 - cond[:, 10]), minlength=mask.sum())
        prob = 1 - first[:, 10]
        assert (chain >= 0).all() and (chain <= prob + 1e-9).all()
        assert (chain[(live & ~side).sum(1)[mask] == 1] == 0).all()
        return np.c_[prob, chain]

    names = ["direct", "aux", "first", "first_aux", "chain", "chain_aux"]
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        outer = predict(np.ones(n, bool), fold)
        pred = np.full((n, len(names)), np.nan)
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(series, series[te])
            p = np.zeros_like(outer)
            p[te] = outer[te]
            p[tr] = predict(tr, ids % 3)
            base = train(x, np.c_[p[:, 0], np.zeros(n)], win, event, tr, te)
            full = train(x, p, win, event, tr, te)
            np.testing.assert_allclose(base[:, :2], full[:, :2], atol=1e-6)
            pred[te] = np.c_[base, full[:, 2:]]
        assert np.isfinite(pred).all()
        loss = (pred - win[:, None]) ** 2
        for label, mask in dict(
            all=np.ones(n, bool), restore=balance == -1, even=balance == 0, ahead=balance >= 1, behind=balance <= -2
        ).items():
            wt = w * mask
            count = np.bincount(ids, weights=wt)
            for j, h in [(0, 0), (1, 0), (2, 0), (4, 0), (4, 2), (4, 1), (5, 3), (5, 1), (5, 4)]:
                diff = loss[:, j] - loss[:, h]
                sums = np.bincount(ids, weights=wt * diff)
                lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        group=label,
                        n=mask.sum(),
                        model=names[j],
                        ref=names[h],
                        brier=np.average(loss[:, j], weights=wt),
                        delta=np.average(diff, weights=wt),
                        low=lo,
                        high=hi,
                        expected=np.average(pred[:, j], weights=wt),
                        observed=np.average(win, weights=wt),
                        chain_brier=np.mean((outer[mask, 1] - (event[mask] == 2)) ** 2),
                    )
                )
        print(split, rows[-9], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldchainwin16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=partial(study, winner=winner))
