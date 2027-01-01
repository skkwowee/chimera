"""Target specificity of nested frozen trade forecasts. Development only."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldpreaim16 import fit
from worldrelaytrade16 import OUT, data, train


def main():
    d, x, code, y, _ = data(alternatives=True)
    groups = np.unique(d.key, return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    series = np.unique(d.series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
    den = np.bincount(series, weights=wt)[sample].sum(1)
    names = d.pair.str.split("|", regex=False)
    scores = []
    prior = pd.read_csv(Path(__file__).parent / "development/worldrelayfreeze16_scores.csv")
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
        pred = np.full((3, len(y)), np.nan)
        trade = pred.copy()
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
            out = np.mean([train(x, code, y, wt, subsets, seed) for seed in (16, 17, 18)], axis=0)
            for h, (tr, te) in enumerate(block):
                src = np.where(te, 0, 1 + series % 3)
                forecasts = out[:, 4 * h + src, np.arange(len(y))].astype(float)
                p = forecasts[0]
                mass = p[:, 2:4].sum(1)
                pooled = np.c_[np.ones(len(y)), x[0], np.log(p[:, 0] / (1 - p[:, 0])), p[:, 2:].sum(1), p[:, 4]]
                for k, q in enumerate(forecasts):
                    ratio = (q[:, 2] - q[:, 3]) / (q[:, 2] + q[:, 3])
                    design = np.c_[pooled, mass * ratio]
                    pred[k, te] = fit(design, y, None, series, masks=[(tr, te)], sample_weight=wt)[te]
                    trade[k, te] = q[te, 2]
        assert np.isfinite(pred).all() and np.isfinite(trade).all()
        np.testing.assert_allclose(
            np.average((pred[0] - y) ** 2, weights=wt), prior.query("split==@split").brier.iloc[0], atol=1e-6, rtol=0
        )
        for task, loss in [("winner", (pred - y) ** 2), ("trade", (trade - (code == 1)) ** 2)]:
            for k, ref in enumerate(["wrong", "omitted"], 1):
                delta = np.bincount(series, weights=wt * (loss[0] - loss[k]))
                low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
                scores.append(
                    dict(
                        split=split,
                        task=task,
                        ref=ref,
                        n=len(y),
                        brier=np.average(loss[0], weights=wt),
                        reference=np.average(loss[k], weights=wt),
                        delta=delta.sum() / wt.sum(),
                        low=low,
                        high=high,
                    )
                )
        print(scores[-4], flush=True)
    pd.DataFrame(scores).to_csv(OUT / "worldrelaymatch16_scores.csv", index=False)


if __name__ == "__main__":
    main()
