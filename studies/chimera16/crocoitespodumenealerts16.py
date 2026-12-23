"""One flag per opening, including all early events as timing errors."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT
from crocoitespodumenelead16 import FILE


def main():
    rows = []
    with np.load(FILE) as a:
        q, j, u, lag = a["q"], a["j"], a["u"], a["lag"]
        n = len(np.unique(q))
        for split in ("strict", "teams", "maps"):
            for mode in ("full", "direct", "context", "static"):
                p = a[split + "_" + mode]
                for name, cuts, risk in (
                    ("delayed", (0.04, 0.06, 0.08, 0.10, 0.15), p[:, 0]),
                    ("within", (0.25, 0.4, 0.6, 0.75), p[:, 1]),
                ):
                    for scope, mask in (("all", q >= 0), ("blind", a["blind"])):
                        for cut in cuts:
                            ix = np.flatnonzero((risk >= cut) & mask)
                            if not len(ix):
                                continue
                            ix = ix[np.lexsort((u[ix], -risk[ix], j[ix], q[ix]))]
                            ix = ix[np.unique(q[ix], return_index=True)[1]]
                            soon = ix[lag[ix] <= 32]
                            late = ix[(lag[ix] > 32) & (lag[ix] <= 64)]
                            hit = late if name == "delayed" else ix[lag[ix] <= 64]
                            median = np.median(lag[hit]) / 64 if len(hit) else np.nan
                            rows.append(
                                dict(
                                    split=split,
                                    mode=mode,
                                    target=name,
                                    scope=scope,
                                    cut=cut,
                                    n=n,
                                    alerts=len(ix),
                                    coverage=len(ix) / n,
                                    early=len(soon),
                                    second_half=len(late),
                                    none=len(ix) - len(soon) - len(late),
                                    hits=len(hit),
                                    false_alerts=len(ix) - len(hit),
                                    forecast=risk[ix].mean(),
                                    observed=len(hit) / len(ix),
                                    median_seconds=median,
                                )
                            )
                            if split == "strict" and mode == "full" and cut == 0.08 and scope == "blind":
                                for subset in (late, soon, ix[lag[ix] > 64]):
                                    for h in subset[:2]:
                                        print(q[h], u[h], 32 + 32 * j[h], lag[h], risk[h])
    pd.DataFrame(rows).to_csv(OUT / "crocoitespodumenealerts.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
