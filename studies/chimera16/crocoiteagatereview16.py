"""One prospective call per opening. Distinguish losing a line,
a vacant line and a named teammate having access when the owner loses it."""

import numpy as np
import pandas as pd
from crocoiteagateaudit16 import FILE, NET, OUT, best, development, pool, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(NET) as b:
        q, w, s = a["q"], a["w"], a["s"]
        i = a["i"]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            p = a[key + "full"].astype(float)
            n = b[key + "full"]
            top = best(p[:, 1], i)
            own = n[:, 0]
            sub = pool(p[:, 1], i)[:, 1]
            case = dict(
                leave=(own, b["y"][:, 0]),
                vacant=(n[:, 1], b["y"][:, 1]),
                backup=(sub, b["y"][:, 3]),
                relief=(own * sub, b["y"][:, 2]),
                named=(own * p[top, 1], a["y"][top, 0]),
                joint=(p[best(p[:, 0], i), 0], a["y"][best(p[:, 0], i), 0]),
                lost_ray=(n[:, 4], b["y"][:, 4]),
                persist=(n[:, 13], b["y"][:, 13]),
            )
            for mode, (prob, y) in case.items():
                for scope, mask in (("all", q >= 0), ("alone", ~a["backup"]), ("defense", w >= 5)):
                    ix = np.flatnonzero(mask)
                    order = ix[np.lexsort((-prob[ix], q[ix]))]
                    highest = order[np.unique(q[order], return_index=True)[1]]
                    for cut in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
                        j = highest[prob[highest] >= cut]
                        if not len(j):
                            continue
                        yes = y[j] > 0
                        rows.append(
                            dict(
                                split=split,
                                scope=scope,
                                mode=mode,
                                cut=cut,
                                rounds=len(s),
                                alerts=len(j),
                                coverage=len(j) / len(s),
                                forecast=prob[j].mean(),
                                precision=yes.mean(),
                                false_alarm=(~yes).sum(),
                                owner_gone=b["y"][j, 6].sum(),
                                backup_at_read=a["backup"][j].sum(),
                                transfer=b["y"][j, 2].sum(),
                                still_out=b["y"][j, 13].sum(),
                            )
                        )
                        if (split, scope) == ("strict", "all") and (mode, cut) in (("vacant", 0.7), ("named", 0.3)):
                            for subset in (j[yes], j[~yes]):
                                if len(subset):
                                    h = subset[0]
                                    k = s[q[h]]
                                    print(
                                        mode,
                                        d.iloc[z["r"][k]][["map", "round"]].to_dict(),
                                        z["t"][k] + 32,
                                        w[h],
                                        a["u"][top[h]],
                                        round(prob[h], 4),
                                        int(y[h]),
                                        b["y"][h, :14],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteagatereview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
