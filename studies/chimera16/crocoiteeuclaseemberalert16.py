"""Bookmark the earliest at-risk player per round at a fixed observation delay."""

import numpy as np
import pandas as pd
from crocoiteeuclasedriftscore16 import OUT
from crocoiteeuclaseemberhazard16 import SPLITS, drift, load, store


def main():
    b, z, _, _ = load()
    rows = []
    with (
        np.load(drift("slot")) as bank,
        np.load(store("volume")) as vol,
        np.load(store("hazard")) as haz,
        np.load(drift("clock")) as c,
    ):
        for delay in (96, 192, 320):
            k = str(delay) + "_"
            i, j = bank[k + "row"], bank[k + "slot"]
            ids = z["r"][b["s"]][i]
            ticks = z["t"][b["s"]][i] + 32 + delay
            lag = c["lag"][i, j] - delay
            n = len(np.unique(ids))
            for split in SPLITS:
                for mode, p in [
                    ("ridge", bank[k + split + "_response"]),
                    ("hazard", haz[split + "_" + k + "response"]),
                    ("total", vol[k + split + "_total"]),
                    ("later", vol[k + split + "_total"]),
                ]:
                    risk = p[:, 2] - (p[:, 0] if mode == "later" else 0)
                    correct = (lag <= 192) & (lag > (32 if mode == "later" else 0))
                    rank = np.lexsort((j, -risk, ticks, ids))
                    for cut in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
                        q = rank[risk[rank] >= cut]
                        if not len(q):
                            continue
                        q = q[np.unique(ids[q], return_index=True)[1]]
                        hit = q[correct[q]]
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
                                observed=len(hit) / len(q),
                                predicted=risk[q].mean(),
                                coverage=len(q) / n,
                                lead=np.median(lead) if len(hit) else np.nan,
                                timely=(lead >= 0.5).sum(),
                            )
                        )
                        if delay == 192 and mode in ("total", "later") and split == "strict" and cut == 0.3:
                            for subset in (hit, q[~correct[q]]):
                                for u in subset[:4]:
                                    print(mode, ids[u], ticks[u], j[u], risk[u], lag[u])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseemberalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
