"""First qualifying spectator forecast per opening at fixed cuts."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import FILE as DATA
from crocoiteeuclasepeelcompare16 import FILE, OUT, PAIR, PAIRS, forecasts, limited


def main():
    rows = []
    with np.load(FILE) as f, np.load(PAIRS) as a, np.load(PAIR) as p, np.load(DATA) as b:
        q, j = a["q"], a["j"]
        n = len(np.unique(b["q"]))
        y = f["y"][:, :, 0].sum(1) > 0
        for split in ("strict", "teams", "maps"):
            pp = forecasts(a, p, f, split + "_")
            for mode in ("full", "mix", "pair", "direct"):
                prob = pp[mode][:, :, 0].sum(1)
                who = pp[mode][:, :, 0].argmax(1)
                actual = f["y"][np.arange(len(q)), who, 0] > 0
                order = np.lexsort((a["rival"], a["actor"], -prob, j, q))
                for scope, flag in dict(all=q >= 0, limited=limited(a)).items():
                    for cut in (0.15, 0.30, 0.45, 0.6):
                        ids = order[flag[order] & (prob[order] >= cut)]
                        if not len(ids):
                            continue
                        ids = ids[np.unique(q[ids], return_index=True)[1]]
                        hit = ids[y[ids]]
                        miss = ids[~y[ids]]
                        lag = a["hit_ally"][hit].min(1)
                        rows.append(
                            dict(
                                split=split,
                                mode=mode,
                                scope=scope,
                                cut=cut,
                                n=n,
                                alerts=len(ids),
                                hits=len(hit),
                                miss=len(miss),
                                coverage=len(ids) / n,
                                forecast=prob[ids].mean(),
                                observed=y[ids].mean(),
                                median_seconds=np.median(lag) / 64 if len(lag) else np.nan,
                                lead_half=(lag > 32).sum(),
                                named=actual[hit].sum(),
                                survived=(a["actor_y"][hit, 1] == 0).sum(),
                            )
                        )
                        if split == "strict" and scope == "limited" and mode == "full" and cut == 0.30:
                            for i in np.r_[hit[:2], miss[:2]]:
                                print(
                                    prob[i],
                                    a["hit_ally"][i].min(),
                                    a["hit_enemy"][i],
                                    a["kill_enemy"][i],
                                    a["actor_y"][i, 1],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepeelwatch.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
