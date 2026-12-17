"""Separate discrimination and calibration in development predictions without refitting."""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts, windows
from sklearn.metrics import roc_auc_score

# isort: split
from swing15 import weights


def score(p, y, w):
    # Fixed deciles only summarize reliability. No labels alter a forecast.
    bins = np.minimum((p * 10).astype(int), 9)
    mass = np.bincount(bins, weights=w, minlength=10)
    avg = np.bincount(bins, weights=w * p, minlength=10) / mass.clip(min=1e-10)
    rate = np.bincount(bins, weights=w * y, minlength=10) / mass.clip(min=1e-10)
    reliability = mass @ ((avg - rate) ** 2)
    resolution = mass @ ((rate - w @ y) ** 2)
    variance = (w @ y) * (1 - w @ y)
    rounded = w @ ((avg[bins] - y) ** 2)
    np.testing.assert_allclose(rounded, variance - resolution + reliability, atol=1e-9)
    return dict(
        brier=w @ ((p - y) ** 2),
        observed=w @ y,
        predicted=w @ p,
        auc=roc_auc_score(y, p, sample_weight=w),
        ece=mass @ abs(avg - rate),
        reliability=reliability,
        resolution=resolution,
        binned_brier=rounded,
    )


def main():
    dev, _, m = load_forecasts()
    _, h, _, _ = development()
    q = windows(dev, h)[1]["quiet"]
    first = dev[q].sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    rows = []
    for split, suffix in [("teams", ""), ("maps", "maps")]:
        pred = {"widepool": np.load(DEST / f"widepool{suffix}-moving.npy").mean(0)}
        if split == "teams":
            pred["incumbent"] = m["candidate"]["win"][:, 1].astype(float)
        for study, mode in [
            ("short", "person"),
            ("value", "now"),
            ("value", "person"),
            ("value", "state"),
            ("value", "rotate"),
            ("value", "team"),
        ]:
            pred[study + "_" + mode] = np.load(OUT / f"{study}-{split}-{mode}.npy").mean(0)
        for sample, frame in dict(all=dev, first=first, quiet=dev[q]).items():
            w = weights(frame) if sample != "quiet" else np.full(len(frame), 1 / len(frame))
            ix = dev.index.get_indexer(frame.index)
            for name, v in pred.items():
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        model=name,
                        windows=len(frame),
                        **score(v[ix], frame.win.to_numpy(), w),
                    )
                )
    table = pd.DataFrame(rows)
    assert len(table) == 45 and np.isfinite(table.select_dtypes("number")).all().all()
    table.to_csv(OUT / "reliability.csv", index=False)
    print(table[table["sample"] == "all"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
