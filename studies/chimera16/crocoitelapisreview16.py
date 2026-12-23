"""Offline spectator alerts with observed lead from +32 to event."""

import numpy as np
import pandas as pd
from crocoitelapisnet16 import LABEL, NAMES
from crocoitelapisscore16 import FILE, OUT, top


def main():
    rows = []
    with np.load(FILE) as a, np.load(LABEL) as b:
        q = a["q"]
        y = a["y"]
        for split in ("strict", "teams", "maps"):
            for mode in ("full", "base", "mute", "solo"):
                p = a[split + "_" + mode]
                for name, mask in (("all", q >= 0), ("unseen", ~a["visible"])):
                    for col in (4, 5, 8, 9, 10, 11):
                        ix = top(p[:, col], q, mask)
                        lag = (b["kill" if col in (8, 9, 10) else "hit"] - 32) / 64
                        for cut in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8):
                            j = ix[p[ix, col] >= cut]
                            if not len(j):
                                continue
                            hit = j[y[j, col] > 0]
                            rows.append(
                                dict(
                                    split=split,
                                    mode=mode,
                                    scope=name,
                                    event=NAMES[col],
                                    cut=cut,
                                    total=len(ix),
                                    alerts=len(j),
                                    coverage=len(j) / len(ix),
                                    forecast=p[j, col].mean(),
                                    precision=len(hit) / len(j),
                                    false_alarm=len(j) - len(hit),
                                    lead=np.median(lag[hit]) if len(hit) else np.nan,
                                    traded=y[hit, 10].sum(),
                                    kills=y[hit, 8].sum(),
                                )
                            )
                            if (split, mode, name, col, cut) == ("strict", "full", "unseen", 9, 0.3):
                                for i in [*hit[:3], *j[y[j, col] == 0][:3]]:
                                    print(
                                        q[i],
                                        a["u"][i],
                                        a["v"][i],
                                        p[i, col],
                                        b["hit"][i],
                                        b["kill"][i],
                                        b["trade"][i],
                                        b["off"][b["look"][i]],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoitelapisreview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
