"""Earliest spectator bookmarks by predicted destination within twelve seconds."""

import numpy as np
import pandas as pd
from crocoiteeuclasenorthnav16 import OUT, store
from crocoiteeuclasenorthnet16 import SPLITS


def main():
    with np.load(store("nav")) as a:
        ids, t, site, lag = a["r"], a["t"], a["site"], a["plant"]
    n = len(np.unique(ids))
    rows = []
    with np.load(store("clock")) as net, np.load(store("net")) as place, np.load(store("bomb")) as bomb:
        carrier = bomb["carrier"]
        for split in SPLITS:
            k = split + "_"
            for name in ("site", "guard", "carry", "risk", "wrong"):
                if name in ("site", "guard"):
                    p, d = place[k + name][:, 1:].T
                else:
                    p = net[k + name][:, 1]
                    d = place[k + "guard"][:, 2]
                prediction = 1 + (d < 0.5).astype(int)
                confidence = p * np.maximum(d, 1 - d)
                for cut in (0.4, 0.6, 0.75, 0.9):
                    a = np.flatnonzero(confidence >= cut)
                    a = a[np.lexsort((t[a], ids[a]))]
                    a = a[np.unique(ids[a], return_index=True)[1]]
                    if not len(a):
                        continue
                    yes = (site[a] == prediction[a]) & (lag[a] <= 768)
                    hit = a[yes]
                    lead = lag[hit] / 64
                    rows.append(
                        dict(
                            split=split,
                            name=name,
                            cut=cut,
                            total=n,
                            n=len(a),
                            hits=len(hit),
                            miss=len(a) - len(hit),
                            wrongsite=((site[a] != prediction[a]) & (lag[a] <= 768)).sum(),
                            predicted=confidence[a].mean(),
                            observed=yes.mean(),
                            lead=np.median(lead) if len(hit) else np.nan,
                            early=(lead >= 5).sum(),
                            coverage=len(a) / n,
                        )
                    )
                    if name == "carry" and split == "strict" and cut == 0.6:
                        for sub in (hit, a[~yes]):
                            for i in sub[:5]:
                                print(ids[i], t[i], round(confidence[i], 3), prediction[i], carrier[i], site[i], lag[i])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenorthalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
