"""Exploratory clock and side effects with event-balanced squared-error accounting."""

import json

import numpy as np
import pandas as pd
from acquire import root


def breakdown(d):
    """Separate squared mean error and variance within each tournament."""
    cells = []
    for _, g in d.groupby("event"):
        a = g.neural - g.expanded
        b = g.blend - g.expanded
        gain = (a * a - b * b).mean()
        bias_gain = a.mean() ** 2 - b.mean() ** 2
        centered_gain = a.var(ddof=0) - b.var(ddof=0)
        np.testing.assert_allclose(gain, bias_gain + centered_gain, atol=1e-14)
        cells.append(
            dict(
                rate=g.expanded.mean(),
                neural_error=a.mean(),
                blend_error=b.mean(),
                five=(g.alive == 5).mean(),
                full=g.full.mean(),
                gain=gain,
                bias_gain=bias_gain,
                centered_gain=centered_gain,
            )
        )
    values = pd.DataFrame(cells)
    return dict(windows=len(d), events=len(values), wins=int((values.gain > 0).sum()), **values.mean().to_dict())


def analyze(d):
    assert d.groupby("event").series.nunique().eq(1).all()
    # Match the same rounds on both sides at every forecast offset.
    keys = ["series", "demo", "freeze"]
    eligible = d.full & (d.alive == 5)
    repeated = d[eligible].groupby(keys).size()
    matched = d[pd.MultiIndex.from_frame(d[keys]).isin(repeated[repeated == 28].index)]
    assert not matched.duplicated(keys + ["seconds", "side"]).any()
    out = {}
    for subset, frame in [("all", d), ("balanced", matched)]:
        by_time = {}
        for name, rows in [
            ("pooled", frame),
            ("early", frame[frame.seconds <= 16]),
            ("late", frame[frame.seconds >= 18]),
            # Post hoc concentration check after inspecting per-second results.
            ("10_and_12", frame[frame.seconds.isin([10, 12])]),
            ("other_offsets", frame[~frame.seconds.isin([10, 12])]),
            *frame.groupby("seconds"),
        ]:
            by_time[str(name)] = {
                key: breakdown(group)
                for key, group in [("both", rows), ("T", rows[rows.side == 0]), ("CT", rows[rows.side == 1])]
            }
        out[subset] = by_time
    return out


if __name__ == "__main__":
    d = pd.read_csv(root / "predictions.csv")
    stats = analyze(d)
    assert abs(stats["all"]["pooled"]["both"]["gain"] - json.loads((root / "metrics.json").read_text())["gain"]) < 1e-12
    for key, results in stats.items():
        for name, values in results.items():
            r = values["both"]
            print(
                key,
                name,
                r["windows"],
                r["events"],
                *(
                    round(r[k], 5)
                    for k in ("rate", "neural_error", "blend_error", "gain", "bias_gain", "centered_gain")
                ),
                *(round(values[side]["gain"], 5) for side in ["T", "CT"]),
            )
    (root / "timing.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    table = pd.DataFrame(
        [
            dict(sample=key, seconds=name, side=side, **row)
            for key, times in stats.items()
            for name, groups in times.items()
            for side, row in groups.items()
        ]
    )
    table.to_csv(root / "timing.csv", index=False, float_format="%.9f")
