"""Post hoc decomposition of the frozen equal mixture. No weight search."""

import json

import numpy as np
import pandas as pd
from acquire import root


def per_window(d):
    linear = 2 * d.blend - d.neural
    assert linear.between(0, 1).all()
    gap = (linear - d.neural).abs()
    n = (d.neural - d.expanded) ** 2
    l = (linear - d.expanded) ** 2
    b = (d.blend - d.expanded) ** 2
    bonus = gap**2 / 4
    np.testing.assert_allclose(b, (n + l) / 2 - bonus, rtol=0, atol=1e-14)
    return pd.DataFrame(
        dict(neural=n, linear=l, blend=b, gap=gap, averaging=bonus, component=(n - l) / 2, gain=n - b, vs_linear=l - b)
    )


def summarize(d, metrics):
    assert d.groupby("event").series.nunique().eq(1).all()
    weights = 1 / d.groupby("event").event.transform("size") / d.event.nunique()
    result = []

    def add(label, mask):
        event = metrics[mask].groupby(d.event[mask]).mean()
        result.append(
            dict(
                subset=label,
                windows=int(mask.sum()),
                events=len(event),
                beats_neural=int((event.gain > 0).sum()),
                beats_linear=int((event.vs_linear > 0).sum()),
                beats_both=int(((event.gain > 0) & (event.vs_linear > 0)).sum()),
                contribution=float((metrics.gain[mask] * weights[mask]).sum()),
                **event.mean().to_dict(),
            )
        )

    add("all", d.seconds > 0)
    add("planned_sparse", d.seconds.isin([4, 14, 24]))
    add("early", d.seconds <= 16)
    add("late", d.seconds >= 18)
    add("10_and_12", d.seconds.isin([10, 12]))
    add("other_offsets", ~d.seconds.isin([10, 12]))
    add("gap_under_5pp", metrics.gap < 0.05)
    add("gap_5_to_under_10pp", (metrics.gap >= 0.05) & (metrics.gap < 0.1))
    add("gap_at_least_10pp", metrics.gap >= 0.1)
    peak = d.seconds.isin([10, 12])
    large = metrics.gap >= 0.1
    add("cross_peak_large", peak & large)
    add("cross_peak_small", peak & ~large)
    add("cross_other_large", ~peak & large)
    add("cross_other_small", ~peak & ~large)
    for event in sorted(d.event.unique()):
        add(event, d.event == event)
    a = pd.DataFrame(result).set_index("subset")
    np.testing.assert_allclose(a.component + a.averaging, a.gain, atol=1e-14)
    for group in [
        ["early", "late"],
        ["10_and_12", "other_offsets"],
        [s for s in a.index if s.startswith("gap_")],
        [s for s in a.index if s.startswith("cross_")],
        list(d.event.unique()),
    ]:
        np.testing.assert_allclose(a.loc[group, "contribution"].sum(), a.loc["all", "gain"], rtol=0, atol=1e-14)
    return a


if __name__ == "__main__":
    d = pd.read_csv(root / "predictions.csv")
    table = summarize(d, per_window(d))
    np.testing.assert_allclose(
        table.loc["all", "gain"], json.loads((root / "metrics.json").read_text())["gain"], rtol=0, atol=1e-14
    )
    table.to_csv(root / "components.csv", float_format="%.10f")
    print(table.head(9).round(6).to_string())
