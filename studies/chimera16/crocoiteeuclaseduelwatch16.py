"""First predicted one-sided casualty per opening, with event lead."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelcompare16 import FILE, NET, OUT, RISK, THIRD, forecasts


def main():
    rows = []
    with np.load(RISK) as a, np.load(THIRD) as b, np.load(NET) as f, np.load(FILE) as joint:
        q = a["q"]
        n = len(np.unique(q))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            ix = a[key + "index"]
            truth, pp = forecasts(a, b, f, joint, split)
            actors = np.column_stack([f["v"][ix], f["u"][ix]])
            lag = f["lag"]
            r = np.arange(len(ix))
            for mode in ("mix", "joint", "strong", "freeze", "transfer_joint"):
                p = pp[mode]
                col = p[:, 1:3].argmax(1)
                victim = actors[r, col]
                prob = p[r, col + 1]
                actual = truth[r, col + 1] > 0
                for cut in (0.25, 0.4, 0.5, 0.6, 0.7):
                    ids = np.flatnonzero(prob >= cut)
                    if not len(ids):
                        continue
                    ids = ids[np.unique(q[ids], return_index=True)[1]]
                    hit = ids[actual[ids]]
                    miss = ids[~actual[ids]]
                    eta = lag[hit, victim[hit]]
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            cut=cut,
                            n=n,
                            alerts=len(ids),
                            coverage=len(ids) / n,
                            hits=len(hit),
                            false_alerts=len(miss),
                            forecast=prob[ids].mean(),
                            observed=actual[ids].mean(),
                            median_seconds=np.median(eta) / 64 if len(eta) else np.nan,
                            lead_half=(eta > 32).sum(),
                            neither=truth[miss, 0].sum(),
                            both=truth[miss, 3].sum(),
                            opposite=truth[miss, 2 - col[miss]].sum(),
                        )
                    )
                    if mode == "mix" and split == "strict" and cut == 0.5:
                        for group in (hit[eta > 32], miss[truth[miss, 3] > 0], miss[truth[miss, 0] > 0]):
                            for h in group[:2]:
                                print(
                                    q[h],
                                    a["j"][h],
                                    victim[h],
                                    actors[h],
                                    prob[h],
                                    lag[h, actors[h]],
                                    a[key + "targets"][h, :4],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduelwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
