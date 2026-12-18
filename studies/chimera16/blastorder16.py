"""Summarize replay spotting before first firearm damage. Outcomes only."""

import numpy as np
import pandas as pd
from history16 import OUT


def main():
    with np.load(OUT / "blastspot-labels-local.npz") as z:
        r, a, b, first, gap = (z[k] for k in ("r", "a", "b", "first", "gap"))
    assert len(r) > 0
    np.testing.assert_array_equal(gap, np.load(OUT / "blastgeom-local.npz")["recent_gap"][r, a, b])
    gun = np.load(OUT / "gunlabels-local.npy")[r, a, b, 0]
    hit = (gun > 0) & (gun <= 64)
    rows = []
    for group, mask in (
        ("near", gap <= 100),
        ("off", (gap > 100) & np.isfinite(gap)),
        ("clear", ~np.isfinite(gap) & (first >= 0)),
    ):
        u = mask & hit
        before = (u & (first < gun)).sum()
        tie = (u & (first == gun)).sum()
        later = (u & (first > gun) & (first <= 64)).sum()
        absent = (u & (first > 64)).sum()
        assert before + tie + later + absent == u.sum()
        rows.append(
            dict(
                group=group,
                pairs=mask.sum(),
                windows=np.unique(r[mask]).size,
                initial_spot=(mask & (first == 0)).sum(),
                any_spot=(mask & (first <= 64)).sum(),
                gun_hit=u.sum(),
                before=before,
                tie=tie,
                after=later,
                absent=absent,
            )
        )
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT / "blastorder.csv", index=False)


if __name__ == "__main__":
    main()
