"""Out-of-fold diagnostic linking expected five-second swings to final win residuals."""

import json

import numpy as np
import pandas as pd
from score import compare, interval, summarize
from terminal import DEST, KINDS, ROOT


def estimate(d, signal):
    frame = d.copy()
    frame["signal"] = signal
    frame["alignment"] = signal * (frame.win - frame.state)
    frame["base"] = (frame.win - frame.state) ** 2
    # Fixed stress test, approximately the 17-point mean state update in roster-change intervals.
    frame["adjusted"] = (frame.win - (frame.state + 0.15 * signal).clip(0, 1)) ** 2
    t = summarize(frame, ["alignment", "base", "adjusted"])
    return dict(
        windows=len(frame),
        alignment=float(t.alignment.mean()),
        positive_series=int((t.alignment > 0).sum()),
        alignment_interval=interval(t.alignment.groupby(level=0).mean().to_numpy()),
        base=t.base.mean(),
        adjusted=t.adjusted.mean(),
        gain=compare(t, "base", "adjusted"),
    )


def main():
    d = pd.read_csv(ROOT / "expanded/predictions.csv")
    rows = pd.read_csv(ROOT / "rows.csv")
    pd.testing.assert_frame_equal(rows, d[rows.columns])
    with np.load(DEST / "held.npz") as z:
        np.testing.assert_array_equal(z["idx"], d.index)
        p = z["p"]
    assert KINDS == ["state", "static_rel", "relational"]
    swing = p[:, :, 2] - p[:, :, 0]
    report = {}
    for name, values in [("ongoing", swing), ("including_end", swing + p[:, :, 4] - p[:, :, 3])]:
        report[name] = {}
        for source, control in [(2, 0), (1, 0), (2, 1)]:
            signal = values[:, source] - values[:, control]
            report[name][KINDS[source] + "_minus_" + KINDS[control]] = estimate(d, signal)
    print(json.dumps(report, indent=2))
    (DEST / "link.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
