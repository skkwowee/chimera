"""One flag per round before the opening exchange develops. Count both
named actors and exact responder, separately from any teammate return."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelchain16 import NET, OUT, RISK, THIRD


def main():
    rows = []
    with np.load(RISK) as a, np.load(THIRD) as b, np.load(NET) as f:
        q = a["q"]
        row = b["row"]
        k = b["k"][row]
        side = b["side"][row]
        n = len(np.unique(q))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            chosen = a[key + "index"]
            selected = b["pair"][row] == chosen[k]
            primary = 0.5 * (f[key + "full"] + f[key + "repeat"])
            probability = primary[b["pair"][row], 7 + side].astype(float)
            for mode in ("full", "freeze", "wrong", "distance"):
                p = b[key + mode][:, 0] * probability
                for cut in (0.01, 0.025, 0.05, 0.10):
                    ix = np.flatnonzero(selected & (p >= cut))
                    if not len(ix):
                        continue
                    ix = ix[np.lexsort((ix, -p[ix], k[ix], q[k[ix]]))]
                    ix = ix[np.unique(q[k[ix]], return_index=True)[1]]
                    direction = row[ix]
                    correct = b["train"][direction]
                    hit = correct & (b["y"][ix, 0] > 0)
                    any_return = a[key + "targets"][k[ix], 1] > 0
                    before = b["kill"][direction[hit]] / 64
                    lag = b["ret"][ix[hit]] / 64
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            cut=cut,
                            n=n,
                            alerts=len(ix),
                            coverage=len(ix) / n,
                            first_kill=correct.sum(),
                            hits=hit.sum(),
                            any_return=any_return.sum(),
                            false_alerts=(~hit).sum(),
                            expected=p[ix].mean(),
                            observed=hit.mean(),
                            first_seconds=np.median(before) if len(before) else np.nan,
                            return_seconds=np.median(lag) if len(lag) else np.nan,
                        )
                    )
                    if split == "strict" and mode == "full" and cut == 0.025:
                        for group in (ix[hit], ix[~hit & correct], ix[~correct]):
                            for h in group[:2]:
                                print(q[k[h]], p[h], b["kill"][row[h]], b["ret"][h], b["ally"][h])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduelreview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
