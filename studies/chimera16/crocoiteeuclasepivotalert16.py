"""Replay bookmarks before plant. All rounds remain eligible even without a plant."""

import numpy as np
import pandas as pd
from crocoiteeuclasepivotvalue16 import OUT, SPLITS, combine, north, store


def main():
    with np.load(north("nav")) as f:
        r, t, lag = f["r"], f["t"], f["plant"]
    total = len(np.unique(r))
    rows = []
    with (
        np.load(north("clock")) as c,
        np.load(store("event")) as e,
        np.load(store("branch")) as b,
        np.load(store("net")) as a,
        np.load(store("trade")) as trade,
    ):
        state = e["state"]
        for split in SPLITS:
            k = split + "_"
            soon = c[k + "carry"][:, 1]
            event, ct, reply, early = b[k + "stock"][:, :4].T
            law = combine(np.c_[event * (1 - ct), event * ct], reply[:, None])
            p = a[k + "kill_path"].astype(float)
            adjusted = p * event[:, None] / p.sum(1, keepdims=True).clip(1e-9)
            tradeprob = (adjusted * trade[k + "range"]).sum(1)
            joint = adjusted.reshape(-1, 2, 5, 5).sum((1, 2))
            selected = joint.argmax(1)
            for name, pred, y in [
                ("early", early, (state >= 1) & (state <= 4) & (e["killTick"] <= 512)),
                ("ct", law[:, 3], state == 3),
                ("t", law[:, 1], state == 1),
                ("trade", tradeprob, e["tradeTick"] > 0),
                ("firstCT", joint.max(1), (e["kill"] >= 0) & (e["kill"] % 5 == selected)),
            ]:
                prob = soon * pred
                for cut in (0.04, 0.06, 0.08, 0.10, 0.12) if name == "trade" else (0.15, 0.25, 0.35, 0.45, 0.55, 0.65):
                    h = np.flatnonzero(prob >= cut)
                    h = h[np.lexsort((t[h], r[h]))]
                    h = h[np.unique(r[h], return_index=True)[1]]
                    if not len(h):
                        continue
                    hit = h[y[h]]
                    lead = (lag[hit] + e["killTick"][hit]) / 64
                    rows.append(
                        dict(
                            split=split,
                            name=name,
                            cut=cut,
                            total=total,
                            n=len(h),
                            hit=len(hit),
                            miss=len(h) - len(hit),
                            slow=(lag[h] > 768).sum(),
                            ties=(state[h] == 5).sum(),
                            predicted=prob[h].mean(),
                            observed=y[h].mean(),
                            leadKill=np.median(lead) if len(hit) else np.nan,
                            leadPlant=np.median(lag[hit] / 64) if len(hit) else np.nan,
                            early=(lag[hit] >= 320).sum(),
                        )
                    )
                    if split == "strict" and cut == (0.08 if name == "trade" else 0.25):
                        for sub in (hit, h[(~y[h]) & (lag[h] <= 768) & (state[h] > 0)]):
                            for u in sub[:4]:
                                print(
                                    name,
                                    r[u],
                                    t[u],
                                    round(prob[u], 4),
                                    lag[u],
                                    e["kill"][u],
                                    e["killTick"][u],
                                    e["tradeTick"][u],
                                    e["return"][u],
                                    int(y[u]),
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepivotalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
