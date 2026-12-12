"""Audit nested splits, matched draws, dependence, and calibration. No training."""

from itertools import combinations

import numpy as np
import pandas as pd
from report import blocks, events, load, root, rows, score

d = pd.read_csv("outputs/chimera08/archive.csv")
assert d.groupby("series").event.nunique().max() == 1
assert d.groupby("demo_index").series.nunique().max() == 1
assert len(d) == 30158 and d.series.nunique() == 48
assert not set(d.series) & {2398107, 2398108}
meta = d.drop_duplicates("demo_index").set_index("demo_index")
counts = d.groupby("demo_index").size()
files = sorted((root / "matched").glob("fit_*.csv"))
for f in files:
    samples = pd.read_csv(f, dtype={"cap": str}).drop_duplicates(["pool", "size"])
    assert len(samples) == 9
    for r in samples.itertuples():
        ids = list(map(int, r.demos.split()))
        z = meta.loc[ids]
        assert r.event not in set(z.event) and z.series.nunique() == r.size
        assert (z["map"] == "de_mirage").sum() == {"mirage": r.size, "half": r.size // 2, "other": 0}[r.pool]
        assert r.windows == (counts.loc[ids].sum() if r.cap == "all" else 112 * r.size)
print("Matched event/draw/cap files verified", len(files))
cols = ["shared_960", "heads_960", "nested"]
records = []
for b in range(len(blocks)):
    if not (root / f"summary_{b}.csv").exists():
        break
    for k in (1, 2):
        for held in combinations(range(10), k):
            test = d.event.isin([events[i] for i in held])
            frame = load(b, "-".join(map(str, held)))
            np.testing.assert_array_equal(frame.index, np.flatnonzero(test))
            assert not set(d.series[test]) & set(d.series[~test])
            missing = ~frame["map"].isin(d.loc[~test, "map"])
            if missing.any():
                np.testing.assert_allclose(frame.heads_960[missing], frame.blend_960[missing], atol=1e-7)
    frame = pd.read_csv(root / f"predictions_{b}.csv.gz")
    pd.testing.assert_frame_equal(frame[rows.columns], rows, check_dtype=False)
    assert np.isfinite(frame[cols]).all().all()
    for cohort, selection in [
        ("archive", frame.event.isin(events)),
        ("Budapest", frame.event == "Budapest"),
        ("StarSeries", frame.event == "StarSeries"),
    ]:
        group = frame[selection]
        for label, subset in [
            ("all", group),
            ("late", group[group.seconds >= 12]),
            ("sparse", group[group.seconds.isin([4, 14, 24])]),
            ("unseen", group[~group["map"].isin(d["map"])]),
        ]:
            if subset.empty:
                continue
            brier = score(subset, cols)
            for name in cols:
                p = subset[name].clip(1e-7, 1 - 1e-7)
                y = subset.expanded
                # Equal weight per event, then per series, then per window.
                weight = 1 / (
                    subset.groupby(["event", "series"]).expanded.transform("size")
                    * subset.groupby("event").series.transform("nunique")
                    * len(brier)
                )
                np.testing.assert_allclose(weight.sum(), 1)
                ll = -np.dot(weight, y * np.log(p) + (1 - y) * np.log1p(-p))
                ece = ((p - y) * weight).groupby(np.floor(p * 10)).sum().abs().sum()
                records.append(
                    [b, cohort, label, len(subset), name, brier[name].mean(), ll, ece, np.dot(weight, p - y)]
                )
    print("Outer and inner fold IDs verified", b)
metrics = pd.DataFrame(records, columns=["block", "cohort", "subset", "n", "model", "brier", "logloss", "ece", "bias"])
metrics.to_csv(root / "robust.csv", index=False)
print(
    metrics[metrics.subset.isin(["all", "sparse", "unseen"])]
    .groupby(["cohort", "subset", "model"])[["brier", "logloss", "ece", "bias"]]
    .mean()
    .round(6)
)
