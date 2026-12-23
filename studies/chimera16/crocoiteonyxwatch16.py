"""Distinct spectator questions. Can a named teammate still watch this
point at the snapshot? Will the original observer have lost their view?"""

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
            prob = a[split + "_full"]
            for group, mask in (("any", q >= 0), ("defense", w >= 5), ("new", ~a["ready"]), ("alone", ~a["backup"][i])):
                for col, sec in ((0, 2), (1, 5)):
                    p = prob[:, col]
                    ids = np.flatnonzero(mask)
                    order = ids[np.lexsort((-p[ids], q[ids]))]
                    top = order[np.unique(q[order], return_index=True)[1]]
                    for cut in (0.25, 0.4, 0.5, 0.65, 0.75, 0.85):
                        j = top[p[top] >= cut]
                        if not len(j):
                            continue
                        hit = a["y"][j, col] > 0
                        replace = a["y"][j, col + 2] > 0
                        both = replace & grid["survive"][q[j], 0 if sec == 2 else 2, w[j]]
                        rows.append(
                            dict(
                                split=split,
                                group=group,
                                seconds=sec,
                                cut=cut,
                                n=len(a["s"]),
                                alerts=len(j),
                                coverage=len(j) / len(a["s"]),
                                forecast=p[j].mean(),
                                precision=hit.mean(),
                                false_alarm=(~hit).sum(),
                                initial=a["ready"][j].sum(),
                                replaced=replace.sum(),
                                live_replace=both.sum(),
                                shift=a["y"][j, 4].sum(),
                            )
                        )
                        if (split, group, sec, cut) == ("strict", "any", 2, 0.65):
                            for subset in (j[both], j[hit & ~replace], j[~hit]):
                                if len(subset):
                                    k = subset[0]
                                    print(
                                        d.iloc[z["r"][s[k]]][["map", "round"]].to_dict(),
                                        z["t"][s[k]] + 32,
                                        w[k],
                                        u[k],
                                        p[k],
                                        a["ready"][k],
                                        a["y"][k],
                                        b["lane"][i[k]],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteonyxwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
