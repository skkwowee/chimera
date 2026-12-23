"""Forecast deaths in the half-to-three second band and count late and premature calls."""

import numpy as np
import pandas as pd
from crocoiteeuclasedriftscore16 import OUT
from crocoiteeuclasedriftslot16 import SPLITS, load, store


def main():
    b, z, _, _ = load()
    rows = []
    with np.load(store("slot")) as bank, np.load(store("clock")) as c:
        for delay in (96, 192, 320):
            k = str(delay) + "_"
            i, j = bank[k + "row"], bank[k + "slot"]
            ids = z["r"][b["s"]][i]
            ticks = z["t"][b["s"]][i] + 32 + delay
            lag = c["lag"][i, j] - delay
            n = len(np.unique(ids))
            for split in SPLITS:
                for mode in ("base", "damage", "all", "response", "swap"):
                    p = bank[k + split + "_" + mode]
                    risk = (p[:, 2] - p[:, 0]).clip(0, 1)
                    rank = np.lexsort((j, -risk, ticks, ids))
                    for cut in (0.1, 0.125, 0.15, 0.175, 0.2, 0.25):
                        q = rank[risk[rank] >= cut]
                        if not len(q):
                            continue
                        q = q[np.unique(ids[q], return_index=True)[1]]
                        hit = q[(lag[q] > 32) & (lag[q] <= 192)]
                        lead = lag[hit] / 64
                        rows.append(
                            dict(
                                split=split,
                                delay=delay,
                                mode=mode,
                                cut=cut,
                                total=n,
                                n=len(q),
                                hits=len(hit),
                                miss=len(q) - len(hit),
                                early=(lag[q] <= 32).sum(),
                                observed=len(hit) / len(q),
                                predicted=risk[q].mean(),
                                coverage=len(q) / n,
                                lead=np.median(lead) if len(hit) else np.nan,
                                timely=(lead >= 0.5).sum(),
                            )
                        )
                        if delay == 192 and mode == "response" and split == "strict" and cut == 0.15:
                            for subset in (hit, q[lag[q] > 192]):
                                for u in subset[:4]:
                                    print(ids[u], ticks[u], j[u], risk[u], lag[u])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasedriftlead.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
