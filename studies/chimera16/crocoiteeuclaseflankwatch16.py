"""At most one flag per round. Decisions use only current and earlier events."""

import numpy as np
import pandas as pd
from crocoiteeuclaseflankscore16 import DATA, OUT, SPLITS, first, sample
from crocoiteeuclaseflankteam16 import FILE as TEAM


def main():
    z = sample()
    rows = []
    with np.load(DATA) as a, np.load(TEAM) as f:
        b = dict(a)
        s = b["s"]
        rnd = z["r"][s]
        total = len(np.unique(rnd))
        y = b["y"].any(1)
        lag = b["lag"]
        seen = b["now"][:, :, 2].any(1)
        for split in SPLITS:
            for mode in ("rich", "cue", "hit"):
                v = f[split + "_" + mode]
                p = v.sum(1)
                top = v.argmax(1)
                correct = b["y"][np.arange(len(y)), top]
                for group, mask in dict(all=s >= 0, hidden=~seen).items():
                    for cut in (0.2, 0.35, 0.5, 0.65):
                        ids = first(rnd, z["t"][s], mask & (p >= cut), p)
                        if not len(ids):
                            continue
                        hits = ids[y[ids]]
                        rows.append(
                            dict(
                                split=split,
                                mode=mode,
                                scope=group,
                                cut=cut,
                                n=total,
                                alerts=len(ids),
                                coverage=len(ids) / total,
                                forecast=p[ids].mean(),
                                observed=y[ids].mean(),
                                hits=len(hits),
                                false_alerts=len(ids) - len(hits),
                                named=correct[ids].sum(),
                                median_lead=np.median(lag[hits]) / 64 if len(hits) else np.nan,
                                lead_half=(lag[hits] > 32).sum(),
                            )
                        )
                        if mode == "hit" and cut == 0.5 and split == "strict" and group == "all":
                            for j in np.r_[hits[:3], ids[~y[ids]][:3]]:
                                print(
                                    round(p[j], 4),
                                    lag[j],
                                    correct[j],
                                    seen[j],
                                    b["now"][j, top[j], :3],
                                    b["fresh"][j, b["v"][j, top[j]]],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseflankwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
