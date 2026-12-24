"""One offline alert per round per rule. Require no later shot or survival to qualify."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverhp16 import SPLITS
from crocoiteeuclasequiverland16 import OUT, store


def main():
    rows = []
    with (
        np.load(store("land")) as n,
        np.load(store("ally")) as a,
        np.load(store("assist")) as net,
        np.load(store("net")) as direct,
    ):
        total = len(np.unique(n["r"]))
        for split in SPLITS:
            k = split + "_"
            for name in ("before", "multi", "after", "loss", "range"):
                if name == "loss":
                    i = np.arange(len(n["r"]))
                    j = n["v"]
                    delay = n["lost"][i, j]
                    y = delay <= 64
                    pred = direct[k + "cover"][:, 1]
                    cuts = (0.6, 0.7, 0.8, 0.9)
                else:
                    i, j = a["i"], a["j"]
                    col = int(name == "after")
                    y = a["y"][:, col]
                    pred = net[k + ("range" if name == "range" else "sight")][:, col]
                    if name == "multi":
                        pred = pred * (a["count"] > 1)
                    delay = a["delay"]
                    cuts = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
                r = n["r"][i]
                tick = n["tick"][i]
                for cut in cuts:
                    ix = np.flatnonzero(pred >= cut)
                    if not len(ix):
                        continue
                    h = ix[np.lexsort((j[ix], -pred[ix], tick[ix], r[ix]))]
                    h = h[np.unique(r[h], return_index=True)[1]]
                    hit = h[y[h]]
                    lead = delay[hit] / 64
                    rows.append(
                        dict(
                            split=split,
                            name=name,
                            cut=cut,
                            total=total,
                            n=len(h),
                            hit=len(hit),
                            miss=len(h) - len(hit),
                            predicted=pred[h].mean(),
                            observed=y[h].mean(),
                            lead=np.median(lead) if len(hit) else np.nan,
                            early=(lead >= 0.5).sum(),
                        )
                    )
                    if split == "strict" and (
                        (name in ("multi", "before") and cut == 0.4) or (name == "loss" and cut == 0.8)
                    ):
                        for sub in (hit, h[~y[h]]):
                            for idx in sub[:4]:
                                u = i[idx]
                                print(
                                    name,
                                    int(y[idx]),
                                    r[idx],
                                    tick[idx],
                                    round(pred[idx], 4),
                                    n["g"][u],
                                    n["v"][u],
                                    j[idx],
                                    delay[idx],
                                    n["lost"][u, n["v"][u]],
                                    n["lost"][u, n["g"][u]],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequiveralert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
