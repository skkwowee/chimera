"""Replay flags for gaining a numerical lead near a site."""

import numpy as np
import pandas as pd
from crocoiteeuclasejointclock16 import FILE as CLOCK
from crocoiteeuclasejointcompare16 import DIRECT, FILE, MIX, OUT, models


def main():
    rows = []
    with np.load(FILE) as a, np.load(MIX) as b, np.load(DIRECT) as c, np.load(CLOCK) as d:
        lead = d["lead"]
        np.testing.assert_array_equal(lead[:, 0], c["before"][:, 2])
        np.testing.assert_array_equal(lead[:, -1], c["y"][:, 2])
        q = np.repeat(a["q"], 4)
        n = len(np.unique(q))
        quiet = np.repeat((d["active"][:, 0] == d["active"][:, -1]).all(1), 4)
        for split in ("strict", "teams", "maps"):
            pp = models(a, b, c, split)
            for mode in ("motion", "compact", "actor", "blend"):
                p = pp[mode][:, 2]
                for cut in (0.15, 0.25, 0.40, 0.5, 0.6, 0.75):
                    ix = np.flatnonzero((p >= cut) & ~lead[:, 0])
                    if not len(ix):
                        continue
                    ix = ix[np.lexsort((ix, -p[ix], ix // 4, q[ix]))]
                    ix = ix[np.unique(q[ix], return_index=True)[1]]
                    hit = ix[lead[ix, -1]]
                    miss = ix[~lead[ix, -1]]
                    wait = np.argmax(lead[hit], axis=1) / 8
                    stable = lead[hit, -3:].all(1)
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            cut=cut,
                            n=n,
                            alerts=len(ix),
                            coverage=len(ix) / n,
                            hits=len(hit),
                            false_alerts=len(miss),
                            forecast=p[ix].mean(),
                            observed=len(hit) / len(ix),
                            median_seconds=np.median(wait) if len(wait) else np.nan,
                            stable=stable.sum(),
                            transient=lead[miss].any(1).sum(),
                            no_death=quiet[hit].sum(),
                        )
                    )
                    if split == "strict" and mode == "motion" and cut == 0.4:
                        for group in (hit[quiet[hit]], miss[lead[miss].any(1)], miss[~lead[miss].any(1)]):
                            for k in group[:2]:
                                t = k // 4
                                side = k // 2 % 2
                                print(k, p[k], d["count"][t, :, side, k % 2], d["count"][t, :, 1 - side, k % 2])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejointreview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
