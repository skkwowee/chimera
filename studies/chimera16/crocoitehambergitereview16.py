"""One trade candidate per opening, including misses and observed
time to first post-read gun damage."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT
from crocoitehambergiterace16 import FILE as RACE
from crocoitehambergiteroute16 import FILE, LABEL, LOCAL


def main():
    rows = []
    with np.load(FILE) as a, np.load(LOCAL) as b, np.load(LABEL) as h, np.load(RACE) as r:
        u = a["u"]
        k = b["killer"]
        q = a["q"]
        ix = np.searchsorted(h["q"] * 100 + 10 * h["u"] + h["v"], q * 100 + 10 * u + k)
        lag = h["kill"][ix]
        contact = np.minimum(h["back"][ix], h["hit"][ix])
        for split in ("strict", "teams", "maps"):
            for mode in ("full", "solo", "base", "self", "sound", "competition"):
                if mode == "competition":
                    p = r[split + "_solo"][:, :, 0].ravel()
                else:
                    p = (
                        b[split + "_" + mode][:, :, 6].mean(1)
                        if mode in ("self", "sound")
                        else a[split + "_" + mode][:, 3]
                    )
                top = p.reshape(-1, 4).argmax(1) + 4 * np.arange(len(a["s"]))
                for cut in (0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
                    j = top[p[top] >= cut]
                    if not len(j):
                        continue
                    hits = j[lag[j] <= 128]
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            cut=cut,
                            total=len(top),
                            coverage=len(j) / len(top),
                            alerts=len(j),
                            predicted=p[j].mean(),
                            correct=len(hits),
                            precision=len(hits) / len(j),
                            false_alarms=len(j) - len(hits),
                            lead=np.median(lag[hits] - 32) / 64 if len(hits) else np.nan,
                            damage=np.median(contact[hits] - 32) / 64 if len(hits) else np.nan,
                            half=(contact[hits] >= 64).sum(),
                            safe=a["y"][hits, 4].sum(),
                        )
                    )
                    if (split, mode, cut) == ("strict", "competition", 0.3):
                        for t in [*hits[:3], *j[lag[j] > 128][:3]]:
                            print(q[t], u[t], p[t], contact[t], lag[t], a["y"][t, 4], a["y"][t, 10], b["own"][t])
    pd.DataFrame(rows).to_csv(OUT / "crocoitehambergitereview.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
