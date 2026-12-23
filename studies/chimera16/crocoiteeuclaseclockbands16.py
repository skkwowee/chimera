"""Timing stratification on the same earliest blended replay alerts."""

import numpy as np
import pandas as pd
from crocoiteeuclaseclockrates16 import CAL, FILE, OLD, OUT, PAIR, PAIRS, POOL, predictions
from crocoiteeuclaseclocksplit16 import share


def main():
    rows = []
    with (
        np.load(FILE) as f,
        np.load(PAIRS) as a,
        np.load(PAIR) as p,
        np.load(OLD) as old,
        np.load(POOL) as b,
        np.load(CAL) as cal,
    ):
        q, j = a["q"], a["j"]
        lag = a["hit_ally"].min(1)
        for split in ("strict", "teams", "maps"):
            pp = predictions(a, f, p, b, old, cal, split)
            for name in ("flat", "balanced"):
                prob = pp[name].sum((1, 2))
                order = np.lexsort((a["rival"], a["actor"], -prob, j, q))
                for cut in (0.15, 0.3, 0.45):
                    ids = order[prob[order] >= cut]
                    ids = ids[np.unique(q[ids], return_index=True)[1]]
                    for mode in ("joint", "history", "balanced"):
                        r = share(pp[mode].sum(1))
                        for early in (True, False):
                            ix = ids[(r[ids] < 0.5) == early]
                            if not len(ix):
                                continue
                            hit = ix[lag[ix] <= 64]
                            rows.append(
                                dict(
                                    split=split,
                                    anchor=name,
                                    cut=cut,
                                    mode=mode,
                                    band="early" if early else "late",
                                    n=len(ix),
                                    forecast=prob[ix].mean(),
                                    hits=len(hit),
                                    miss=len(ix) - len(hit),
                                    early=(lag[ix] <= 32).sum(),
                                    late=(lag[hit] > 32).sum(),
                                    expected_late=(prob[ix] * r[ix]).mean(),
                                    late_rate=(lag[hit] > 32).sum() / len(ix),
                                    median_seconds=np.median(lag[hit]) / 64 if len(hit) else np.nan,
                                )
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseclockbands.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
