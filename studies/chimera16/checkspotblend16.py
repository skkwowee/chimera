"""Independent replay-by-replay reconstruction of the spotting update."""

import numpy as np
import pandas as pd
from cuecheck16 import devlinks
from history16 import OUT, development, load_forecasts
from scipy.special import expit, logit, softmax


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    visible = devlinks(dev)[:, -1]
    live = h[:n, -1, :, 5] > 0
    flagged = visible.any((1, 2))
    post = h[:n, -1, 0, 13] > 0
    report = pd.read_csv(OUT / "spotblend.csv")
    assert len(report) == 12

    def score(p):
        return (
            dev.assign(error=(dev.win - p) ** 2)
            .groupby(["series", "demo", "round"])
            .error.mean()
            .groupby(level=0)
            .mean()
            .mean()
        )

    for split in ("teams", "maps"):
        bank = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        inc = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"].astype(float)
        phase = np.load(OUT / f"zoneodds-{split}-local.npz")["plant"].copy()
        phase[post] = np.load(OUT / f"converge-{split}-local.npz")["mix_event"][post]
        for key in ("shared", "both"):
            shift = np.zeros(n)
            for i in np.flatnonzero(flagged):
                for seed in bank:
                    row = seed[i]
                    mass = np.r_[row[:, 21] * live[i], row[0, 22]]
                    condition = np.r_[row[:, 23], row[0, 24]]
                    logits = np.log(mass.clip(min=1e-30))
                    for j in np.flatnonzero(visible[i].any(0)):
                        valid = live[i] & (np.arange(10) // 5 != j // 5)
                        p = row[valid, j]
                        total = expit(logit(p.sum()) + np.log(2))
                        assignment = p * (1 + visible[i, valid, j]) if key == "both" else p
                        severity = row[valid, j + 10]
                        risk = total * np.average(severity, weights=assignment)
                        logits[j] += logit(risk) - logit(p @ severity)
                    shift[i] += ((softmax(logits) - mass) @ condition) / len(bank)
            saved = np.load(OUT / f"spotpath-{split}-local.npz")[key]
            np.testing.assert_allclose(shift, saved, atol=1e-10)
            for row in report[(report.split == split) & (report.adjustment == key)].itertuples():
                start = phase if row.start == "phase" else inc
                pred = (start + shift).clip(0, 1)
                np.testing.assert_array_equal(pred[~flagged], start[~flagged])
                ref = inc if row.control == "base" else start
                np.testing.assert_allclose([score(pred), score(ref)], [row.brier, row.reference], rtol=0, atol=1e-10)
            print("Verified", split, key)


if __name__ == "__main__":
    main()
