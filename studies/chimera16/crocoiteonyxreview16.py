"""One forecast per round. Select the highest scoring directed pair."""

import numpy as np
import pandas as pd
from crocoiteonyxaudit16 import FILE, OUT, OWNER, development, sample
from crocoiteonyxnet16 import GRID


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(OWNER) as b, np.load(GRID) as grid:
        i = a["i"]
        q = a["q"][i]
        w = a["w"][i]
        s = a["s"][q]
        u = a["u"]
        for split in ("strict", "teams", "maps"):
            for mode in ("full", "still", "mute"):
                p = a[split + "_" + mode]
                for scope, ok in (("all", q >= 0), ("fresh", ~a["backup"][i]), ("defense", w >= 5)):
                    for col, sec in ((2, 2), (3, 5)):
                        prob = p[:, col]
                        ids = np.flatnonzero(ok)
                        order = ids[np.lexsort((-prob[ids], q[ids]))]
                        top = order[np.unique(q[order], return_index=True)[1]]
                        for cut in (0.1, 0.2, 0.3, 0.4, 0.5, 0.65):
                            j = top[prob[top] >= cut]
                            if not len(j):
                                continue
                            right = a["y"][j, col] > 0
                            taken = np.bincount(i, weights=a["y"][:, col]) > 0
                            rows.append(
                                dict(
                                    split=split,
                                    scope=scope,
                                    model=mode,
                                    sec=sec,
                                    cut=cut,
                                    rounds=len(a["s"]),
                                    eligible=len(top),
                                    alerts=len(j),
                                    coverage=len(j) / len(a["s"]),
                                    forecast=prob[j].mean(),
                                    precision=right.mean(),
                                    false_alarm=(~right).sum(),
                                    wrong_person=(~right & taken[i[j]]).sum(),
                                    no_transfer=(~taken[i[j]]).sum(),
                                    owner_survives=grid["survive"][q[j], 0 if sec == 2 else 2, w[j]].mean(),
                                )
                            )
                            if (split, mode, scope, sec, cut) == ("strict", "full", "all", 2, 0.3):
                                for subset in (j[right], j[~right]):
                                    if len(subset):
                                        k = subset[0]
                                        print(
                                            d.iloc[z["r"][s[k]]][["map", "round"]].to_dict(),
                                            z["t"][s[k]] + 32,
                                            w[k],
                                            u[k],
                                            prob[k],
                                            b["backup"][i[k]],
                                            a["y"][k],
                                            grid["survive"][q[k], 0, w[k]],
                                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteonyxreview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
