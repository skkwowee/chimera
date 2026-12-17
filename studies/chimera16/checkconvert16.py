"""Reconstruct winner scores and test concentration across maps and series."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    dev, _, _ = load_forecasts()
    y = dev.win.to_numpy()
    report = pd.read_csv(OUT / "convert.csv")
    rows = []
    for split in ("teams", "maps"):
        pred = dict(np.load(OUT / f"convert-{split}-local.npz"))
        scores = {}
        for name, p in pred.items():
            assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
            scores[name] = (
                dev.assign(err=(p - y) ** 2)
                .groupby(["series", "demo", "round"])
                .err.mean()
                .groupby(level=0)
                .mean()
                .mean()
            )
        tests = report[(report.split == split) & (report.task == "winner")]
        assert len(tests) == 24
        for r in tests.itertuples():
            np.testing.assert_allclose(
                [scores[r.recipe], scores[r.control]], [r.brier, r.reference], atol=1e-12, rtol=0
            )
        for recipe in ("direct_only", "social_only", "social_joint"):
            p = pred[recipe]
            base = pred["timing"]
            frame = dev.assign(gain=(base - y) ** 2 - (p - y) ** 2)
            for group in ("map", "series"):
                values = []
                for name in frame[group].unique():
                    subset = frame[frame[group] != name]
                    values.append(
                        subset.groupby(["series", "demo", "round"]).gain.mean().groupby(level=0).mean().mean()
                    )
                rows.append(
                    dict(
                        split=split,
                        recipe=recipe,
                        removed=group,
                        count=len(values),
                        positive=sum(v > 0 for v in values),
                        minimum=min(values),
                        maximum=max(values),
                        mean_abs_shift=np.abs(p - base).mean(),
                        max_abs_shift=np.abs(p - base).max(),
                    )
                )
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT / "convertcheck.csv", index=False)


if __name__ == "__main__":
    main()
