"""Fixed-volume offline replay selection and opening assignment controls. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldlinehit16 import OUT, compare, fit, main


def rotate(groups):
    order = np.argsort(groups, kind="stable")
    keys = groups[order]
    start = np.searchsorted(keys, keys)
    end = np.searchsorted(keys, keys, side="right")
    perm = np.empty_like(order)
    perm[order] = order[start + (np.arange(len(order)) - start + 1) % (end - start)]
    np.testing.assert_array_equal(groups, groups[perm])
    return perm


def evaluate(d, k, g, src, dst, first, open_line, x):
    n = len(d)
    hit = first < 99
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    count = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))

    def interval(diff, index):
        sums = np.bincount(index, weights=diff)
        mass = np.bincount(index)
        return np.quantile(sums[sample].sum(1) / mass[sample].sum(1), [0.025, 0.975])

    perm = rotate(20 * g + 2 * src + (dst == k[g]))
    assert (dst[perm] != dst).sum() == (perm != np.arange(len(g))).sum()
    shuffled = np.lexsort((np.random.default_rng(16).random(len(g)), g))
    np.testing.assert_array_equal(g[shuffled], g)
    print("changed positives", open_line[perm][~open_line].sum(), open_line[shuffled][~open_line].sum())
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        masks = [(~np.isin(series[g], series[fold == f]), fold[g] == f) for f in np.unique(fold)]
        direct = fit(x, hit, fold[g], series[g])
        models = dict(direct=direct)
        for name, labels in [("staged", open_line), ("target", open_line[perm]), ("round", open_line[shuffled])]:
            prob = fit(x, labels, fold[g], series[g])
            pos = fit(x, hit, fold[g], series[g], masks=[(tr & labels, te) for tr, te in masks])
            neg = fit(x, hit, fold[g], series[g], masks=[(tr & ~labels, te) for tr, te in masks])
            models[name] = prob * pos + (1 - prob) * neg
            if name == "staged":
                models["rotate_score"] = prob[perm] * pos + (1 - prob[perm]) * neg
        loss = (models["staged"] - hit) ** 2
        for volume in (0.1, 0.2, 0.3):
            scores = {}
            for name, p in models.items():
                rank = np.lexsort((dst, src, -p, g))
                pick = rank[np.r_[True, np.diff(g[rank]) != 0]]
                np.testing.assert_array_equal(g[pick], np.arange(n))
                selected = np.zeros(n, bool)
                for f in np.unique(fold):
                    pool = np.flatnonzero(fold == f)
                    order = np.argsort(-p[pick[pool]], kind="stable")
                    selected[pool[order[: round(len(pool) * volume)]]] = True
                good = selected & hit[pick]
                timely = good & (first[pick] >= 32)
                scores[name] = (pick, selected, good, timely)
            top, calls, right, early = scores["staged"]
            for name, (pick, selected, good, timely) in scores.items():
                assert selected.sum() == calls.sum()
                err = (models[name] - hit) ** 2
                lo, hi = interval(loss - err, ids[g])
                hlo, hhi = interval(right.astype(float) - good, ids)
                tlo, thi = interval(early.astype(float) - timely, ids)
                rows.append(
                    dict(
                        split=split,
                        volume=volume,
                        model=name,
                        rounds=n,
                        brier=err.mean(),
                        staged_delta=loss.mean() - err.mean(),
                        low=lo,
                        high=hi,
                        calls=selected.sum(),
                        expected=models[name][pick[selected]].sum(),
                        hits=good.sum(),
                        false=(selected & ~good).sum(),
                        quarter=(good & (first[pick] >= 16)).sum(),
                        half=timely.sum(),
                        changed_top=(top != pick).sum(),
                        shared_calls=(calls & selected).sum(),
                        hit_low=hlo,
                        hit_high=hhi,
                        half_low=tlo,
                        half_high=thi,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "worldlinebudget16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=partial(compare, extension=evaluate))
