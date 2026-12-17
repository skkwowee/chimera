# ruff: noqa: I001
"""Paired winner metrics for histories and controls. Only development forecasts are read."""

import sys

import numpy as np
import pandas as pd
from history16 import DEST, MODES, OUT, SEEDS, development, load_forecasts, windows
from firstweight15 import interval
from swing15 import weights


def main(test=False, profile="history", modes=MODES):
    dev, _, models = load_forecasts()
    _, h, _, _ = development()
    prev, groups = windows(dev, h)
    y = dev.win.to_numpy()
    n = len(dev)
    quiet = dev[groups["quiet"]]
    keys = ["series", "demo", "round"]
    first = quiet.sort_values("seconds").drop_duplicates(keys)
    assert len(first) == 571 and len(quiet) == 3207
    rows = []
    for split, suffix in [("teams", ""), ("maps", "maps")]:
        p = {}
        for mode in modes:
            path = OUT / f"{profile}-{split}-{mode}.npy"
            v = np.load(path) if not test else np.full((len(SEEDS), n), 0.5)
            assert v.shape == (len(SEEDS), n) and v.min() >= 0 and v.max() <= 1
            p[mode] = v.mean(0)
        p["widepool"] = np.load(DEST / f"widepool{suffix}-moving.npy").mean(0)
        if split == "teams":
            p["incumbent"] = models["candidate"]["win"][:, 1].astype(float)
            np.testing.assert_allclose(weights(dev) @ ((p["incumbent"] - y) ** 2), 0.15264038695, atol=1e-8)
        for sample, frame in dict(
            all=dev, first=first, quiet=quiet, stable=dev[groups["stable"]], changed=dev[groups["changed"]]
        ).items():
            ix = dev.index.get_indexer(frame.index)
            assert (ix >= 0).all()
            w = weights(frame) if sample != "quiet" else np.full(len(ix), 1 / len(ix))
            candidates = {k: v[ix] for k, v in p.items()}
            if sample != "all":
                assert (prev[ix] >= 0).all()
                candidates["prior"] = p["person"][prev[ix]]
            new = (candidates["person"] - y[ix]) ** 2
            for name, v in candidates.items():
                if name == "person":
                    continue
                old = (v - y[ix]) ** 2
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(frame),
                        control=name,
                        recipe="person",
                        observed=w @ y[ix],
                        predicted=w @ candidates["person"],
                        reference=w @ old,
                        brier=w @ new,
                        **interval(frame, w, old - new),
                    )
                )
    report = pd.DataFrame(rows)
    assert (
        len(report) == 63 + 10 * (len(modes) - len(MODES)) and np.isfinite(report.select_dtypes("number")).all().all()
    )
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    if not test:
        report.to_csv(OUT / f"{profile}.csv", index=False)
    print(report[report["sample"] == "all"].round(6).to_string(index=False))


if __name__ == "__main__":
    main("--test" in sys.argv, "short" if "--short" in sys.argv else "blind" if "--blind" in sys.argv else "history")
