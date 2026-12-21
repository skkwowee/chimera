"""Spectator alerts for a particular player's presence at +5s.

Take the first qualifying pause per round for each side and slice.
An alert targets a current survivor outside 650 radar route units of
the cutoff focus. Require sampled, living, preplant presence within
650 at the horizon. Early plants and round ends are competing misses.
No label or outcome is used for selection. Report four missing future
snapshots separately. Compare frozen scores on the original calls.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from larchearly16 import LINK, WIN
from leanwarn16 import bounds
from oaknet16 import path, read


def main():
    z = read()
    d = development()[0]
    r = z["r"]
    group = z["group"]
    with np.load(OUT / "oakmix-strict-review-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        plant = f["pool"] @ LINK[:, 1]
        value = f["pool"] @ WIN
    model = {}
    for key in ("joint", "back", "wrong", "quiet", "swap"):
        with np.load(path("strict", key)) as f:
            np.testing.assert_array_equal(r, f["r"])
            model[key] = f["actor"][:, :, 0]
    p = model["joint"]
    eligible = z["live"] & (z["near"] > 650)
    pulse = z["action"][:, :, :2].sum(2) > 0
    sight = z["action"][:, :, 6:8].sum(2) > 0
    damage = z["action"][:, :, 4:6].sum(2) > 0
    rows = []
    for label, who in [("T", np.arange(10) < 5), ("CT", np.arange(10) >= 5)]:
        for tag, mask in dict(
            all=eligible,
            step=eligible & pulse & ~sight,
            screen=eligible & sight,
            hit=eligible & damage,
            far=eligible & (z["near"] >= 1000),
        ).items():
            k = mask & who
            for threshold in (0.30, 0.50):
                i, j = np.where(k & (p >= threshold))
                order = np.lexsort((j, -p[i, j], r[i], group[i]))
                ids = order[np.unique(group[i[order]], return_index=True)[1]]
                a, b = i[ids], j[ids]
                keep = z["known"][a]
                a, b = a[keep], b[keep]
                if len(a) < 2:
                    continue
                yes = z["aux"][a, b, 0]
                lo, hi = bounds(yes, d.series.to_numpy()[r[a]])
                row = dict(
                    side=label,
                    scope=tag,
                    threshold=threshold,
                    rounds=len(np.unique(group[k.any(1)])),
                    calls=len(ids),
                    missing=(~keep).sum(),
                    hits=yes.sum(),
                    rate=yes.mean(),
                    lo=lo,
                    hi=hi,
                    forecast=p[a, b].mean(),
                    lost=(z["site"][a] >= 4).sum(),
                    death=z["aux"][a, b, 1].sum(),
                    plants=plant[a].mean(),
                    twin=value[a].mean(),
                )
                for name, v in model.items():
                    row[name] = np.square(v[a, b] - yes).mean()
                rows.append(row)
                if tag == "step" and threshold == 0.5:
                    for hit in (True, False):
                        options = np.flatnonzero(yes == hit)
                        if len(options):
                            idx = options[np.argmax(p[a[options], b[options]])]
                            s, j0 = a[idx], b[idx]
                            u = r[s]
                            m = d.iloc[u]
                            print(
                                label,
                                hit,
                                u,
                                m.pair,
                                m["map"],
                                m["round"],
                                m.seconds,
                                j0 % 5 + 1,
                                "gap",
                                round(z["near"][s, j0]),
                                "approach",
                                round(125 * z["move"][s, j0, 0]),
                                "forecast",
                                p[s, j0],
                                "plant",
                                plant[s],
                                "win",
                                value[s],
                                "state",
                                z["site"][s],
                                "result",
                                m.win,
                            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "oakcall.csv", index=False, float_format="%.9f")
    print(table[table.threshold.eq(0.5)].iloc[:, :13].to_string(index=False))


if __name__ == "__main__":
    main()
