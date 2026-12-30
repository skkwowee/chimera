"""Fixed first-hit deadline with separate at-risk training cohorts. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldobservedbreak16 import OUT, fit, joint, main, run


def collect(d, u, v, mat, direct, victim, roles, obs, win, lead):
    return d, u, v, mat, direct, victim, roles, obs, win, lead


def compare(*args):
    data = {t: run(*args, offset=t, audit=collect) for t in (8, 16)}
    common = data[16][0]

    def keys(d):
        return pd.MultiIndex.from_frame(d[["trigger_row", "trigger_tick"]])

    shared = keys(data[8][0]).get_indexer(keys(common))
    assert (shared >= 0).all() and len(shared) == 611
    for idx in (5, 8, 9):
        np.testing.assert_array_equal(data[8][idx][shared], data[16][idx])
    rows = []
    for split in ("series", "maps"):
        reference = {}
        for t in (8, 16):
            d, u, v, mat, direct, victim, roles, obs, win, lead = data[t]
            series = d.series.to_numpy()
            fold = (
                np.unique(series, return_inverse=True)[1] % 5
                if split == "series"
                else np.unique(d["map"], return_inverse=True)[1]
            )
            if t == 8:
                prior = fold[shared]
            else:
                np.testing.assert_array_equal(prior, fold)
            p = joint(mat, u, v, victim, series, fold)
            weights = np.column_stack([(p[:, :10] * (roles == idx)).sum(1) for idx in range(4)] + [p[:, 10]])
            np.testing.assert_allclose(weights.sum(1), 1)
            direct_pred = fit(direct, win, fold, series)
            _, coef = fit(np.c_[direct, np.eye(5)[obs, :4]], win, fold, series, coefficients=True)
            branches = expit((coef[:, :-4] * direct).sum(1)[:, None] + np.c_[coef[:, -4:], np.zeros(len(d))])
            scores = dict(
                victim=-np.log(p[np.arange(len(d)), victim]),
                direct=(direct_pred - win) ** 2,
                integrated=((weights * branches).sum(1) - win) ** 2,
            )
            ix = shared if t == 8 else np.arange(len(d))
            ids = np.unique(series[ix], return_inverse=True)[1]
            counts = np.bincount(ids)
            sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
            call = p[:, :10].max(1) >= 0.7
            right = p[:, :10].argmax(1) == victim
            for name, values in scores.items():
                if t == 8:
                    reference[name] = values[ix]
                diff = values[ix] - reference[name]
                sums = np.bincount(ids, weights=diff)
                lo, hi = np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        ticks=t,
                        metric=name,
                        eligible=len(d),
                        common=len(ix),
                        all_score=values.mean(),
                        score=values[ix].mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        calls=call.sum(),
                        false=(call & ~right).sum(),
                        quarter=(call & right & (lead - t >= 16)).sum(),
                        common_calls=call[ix].sum(),
                        common_expected=p[ix][call[ix], :10].max(1).sum(),
                        common_false=(call & ~right)[ix].sum(),
                        common_quarter=(call & right & (lead - t >= 16))[ix].sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "worldcheckpoints16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=compare, with_state=True)
