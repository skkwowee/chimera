"""First-hit outcome descriptions by forecast-time potential sight and support.

Split a window's unit mass equally over simultaneous first-hit links.
A teammate supports a player when the teammate can potentially see that player's opponent.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from convert16 import outcomes
from firstrike16 import I, J
from history16 import development, load_forecasts
from perception16 import channels


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    live = h[:, -1, :, 5] > 0
    mass, target = outcomes(live[:, I] & live[:, J])
    row, edge = np.where(mass[:n])
    a, b = I[edge], J[edge]
    w = mass[row, edge]
    result = target[row, edge]
    assert len(np.unique(row)) == 1561
    np.testing.assert_allclose(w.sum(), 1561, atol=1e-5, rtol=0)
    ids = np.arange(10)
    info = channels(h, True)
    records = []
    for name in ("available", "unimpaired"):
        vis = info[name][:, -1]
        fwd = vis[row, a, b]
        rev = vis[row, b, a]
        help_a = (vis[row, :, b] & (ids // 5 == a[:, None] // 5) & (ids != a[:, None])).any(1)
        help_b = (vis[row, :, a] & (ids // 5 == b[:, None] // 5) & (ids != b[:, None])).any(1)
        for label, mask in (
            ("all", w > 0),
            ("attacker", fwd & ~rev),
            ("victim", rev & ~fwd),
            ("both", fwd & rev),
            ("neither", ~fwd & ~rev),
        ):
            for role, sub in (
                ("all", mask),
                ("attacker", mask & help_a & ~help_b),
                ("victim", mask & help_b & ~help_a),
                ("both", mask & help_a & help_b),
                ("neither", mask & ~help_a & ~help_b),
            ):
                if not sub.any():
                    continue
                totals = np.bincount(result[sub], weights=w[sub], minlength=3)
                rates = totals / totals.sum()
                records.append(
                    dict(
                        channel=name,
                        sight=label,
                        support=role,
                        windows=len(np.unique(row[sub])),
                        series=dev.series.iloc[row[sub]].nunique(),
                        links=sub.sum(),
                        mass=totals.sum(),
                        victim_first=totals[1],
                        attacker_first=totals[2],
                        other=totals[0],
                        victim_rate=rates[1],
                        attacker_rate=rates[2],
                    )
                )
    t = pd.DataFrame(records)
    for _, group in t.groupby(["channel", "sight"]):
        np.testing.assert_allclose(group.iloc[0].mass, group.iloc[1:].mass.sum())
    print(t[(t.support == "all") | (t.sight == "all")].round(4).to_string(index=False))
    t.to_csv(Path(__file__).parent / "development" / "visionfate.csv", index=False)


if __name__ == "__main__":
    main()
