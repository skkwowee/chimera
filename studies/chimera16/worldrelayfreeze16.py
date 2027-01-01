"""Nested frozen forecasts for trade versus survival. Development only."""

import numpy as np
import pandas as pd
from worldpreaim16 import fit
from worldrelaytrade16 import OUT, data, train


def shuffle(rng, strata, ratio, mass):
    order = np.lexsort((rng.random(len(strata)), strata))
    start = np.r_[0, 1 + np.flatnonzero(np.diff(strata[order]))]
    end = np.r_[start[1:], len(order)]
    perm = np.roll(order, -1)
    perm[end - 1] = order[start]
    assert (strata[order] == strata[perm]).all()
    result = ratio.copy()
    result[order] = ratio[perm]
    return result * mass, end - start


def main():
    d, x, code, y, _ = data()
    groups = np.unique(d.key, return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    series = np.unique(d.series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
    den = np.bincount(series, weights=wt)[sample].sum(1)
    names = d.pair.str.split("|", regex=False)
    scores = []
    for split, fold in [
        ("series", series % 5),
        ("maps", np.unique(d["map"], return_inverse=True)[1]),
        ("teams", np.unique(d.pair, return_inverse=True)[1]),
    ]:
        masks = []
        for val in np.unique(fold):
            te = fold == val
            tr = ~np.isin(series, series[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert tr.any() and not np.isin(series[te], series[tr]).any()
            masks.append((tr, te))
        pred = np.full((13, len(y)), np.nan)
        singleton = small = 0
        rng = np.random.default_rng(732)
        for start in range(0, len(masks), 4):
            block = masks[start : start + 4]
            subsets = []
            for tr, te in block:
                subsets.append((tr, te))
                for k in range(3):
                    inner = tr & (series % 3 != k)
                    held = tr & (series % 3 == k)
                    assert inner.any() and not np.isin(series[inner], series[held | te]).any()
                    subsets.append((inner, held))
            forecast = np.mean([train(x, code, y, wt, subsets, seed)[1] for seed in (16, 17, 18)], axis=0)
            for h, (tr, te) in enumerate(block):
                # Select the outer fit for test and the corresponding inner fit for train.
                src = np.where(te, 0, 1 + series % 3)
                p = forecast[4 * h + src, np.arange(len(y))].astype(float)
                np.testing.assert_allclose(p[:, 1:].sum(1), 1, atol=1e-6)
                risk = p[:, 2:].sum(1)
                mass = p[:, 2:4].sum(1)
                diff = p[:, 2] - p[:, 3]
                ratio = diff / mass
                manpower = np.rint(5 * (x[:, 0] - x[:, 3])).astype(int)
                strata = 1000 * src + 100 * np.sign(manpower).astype(int) + np.minimum(9, (10 * risk).astype(int))
                # Excluded rows never donate to training or test.
                strata[~(te | tr)] = 10000
                base = np.c_[np.ones(len(y)), x, np.log(p[:, 0] / (1 - p[:, 0]))]
                pooled = np.c_[base, risk, p[:, 4]]
                designs = [base, pooled, np.c_[pooled, diff]]
                for _ in range(10):
                    control, sizes = shuffle(rng, strata, ratio, mass)
                    designs.append(np.c_[pooled, control])
                test_sizes = sizes[: len(np.unique(strata[te]))]
                assert test_sizes.sum() == te.sum()
                singleton += (test_sizes == 1).sum()
                small += test_sizes[test_sizes < 5].sum()
                for k, design in enumerate(designs):
                    pred[k, te] = fit(design, y, None, series, masks=[(tr, te)], sample_weight=wt)[te]
        assert np.isfinite(pred).all()
        loss = (pred - y) ** 2
        for ref, base in [("state", loss[0]), ("pooled", loss[1]), ("shuffle", loss[3:].mean(0))]:
            delta = np.bincount(series, weights=wt * (loss[2] - base))
            low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
            scores.append(
                dict(
                    split=split,
                    ref=ref,
                    n=len(y),
                    singleton=singleton,
                    small=small,
                    brier=np.average(loss[2], weights=wt),
                    reference=np.average(base, weights=wt),
                    delta=delta.sum() / wt.sum(),
                    low=low,
                    high=high,
                )
            )
        print(scores[-2], flush=True)
    pd.DataFrame(scores).to_csv(OUT / "worldrelayfreeze16_scores.csv", index=False)


if __name__ == "__main__":
    main()
