"""Bustamite. Spectator first death-risk crossing per round.

Take the highest risk in each role at each miss. Gap requires a new
projected incoming camera line and 15 percentage points over Current.
Lead is seconds among successes. Development only.
"""

import numpy as np
import pandas as pd
from bustamitefield16 import FILE, development, m
from bustamiterays16 import FILE as RAYS
from johannseniteaudit16 import slot
from johannsenitenet16 import e


def main():
    d = development()[0]
    with np.load(FILE) as f:
        z = dict(f)
    r, t, u = z["r"], z["t"], z["u"]
    with np.load(RAYS) as f:
        ix = np.searchsorted((10 * f["r"] + f["u"]) * 10**7 + f["t"], (10 * r + u) * 10**7 + t)
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k][ix], z[k])
        rays = f["rays"][ix]
    cam = rays[:, :, :, :3, 1] & rays[:, :, :, :3, 2]
    opened = (~cam[:, :, :, 0] & cam[:, :, :, 1:].any(3)).any(1)
    base = z["strict_current"][:, 3:40:4]
    move = z["strict_stride"][:, 3:40:4]
    actor = np.arange(10) == u[:, None]
    ally = np.arange(10) // 5 == u[:, None] // 5
    rows = []
    for role, keep in (("actor", actor), ("mate", ally & ~actor), ("rival", ~ally)):
        ok = keep & z["live"]
        n = len(np.unique(r[ok.any(1)]))
        for tag, prob, mask in (
            ("base", base, ok),
            ("stride", move, ok),
            ("opening", move, ok & opened),
            ("gap", move, ok & opened & (move - base >= 0.15)),
        ):
            value = np.where(mask, prob, -1)
            who = value.argmax(1)
            score = value.max(1)
            for cut in (0.15, 0.25, 0.35, 0.5, 0.65):
                i = e.first_crossing(z, score, cut)
                if not len(i):
                    continue
                lag = z["die"][i, who[i]]
                yes = lag <= 64
                lead = lag[yes] / 64
                rows.append(
                    dict(
                        role=role,
                        model=tag,
                        cut=cut,
                        rounds=n,
                        calls=len(i),
                        hits=yes.sum(),
                        miss=(~yes).sum(),
                        forecast=score[i].mean(),
                        observed=yes.mean(),
                        base=base[i, who[i]].mean(),
                        lead=np.median(lead) if len(lead) else np.nan,
                        usable=(lead >= 0.25).sum(),
                        win=z["win"][i].mean(),
                    )
                )
                if tag == "gap" and cut == 0.35:
                    for flag in (True, False):
                        subset = i[yes == flag]
                        if len(subset):
                            h = subset[score[subset].argmax()]
                            rec = d.iloc[r[h]]
                            print(
                                role,
                                rec.pair,
                                rec["map"],
                                rec["round"],
                                t[h],
                                slot(u[h]),
                                slot(who[h]),
                                base[h, who[h]],
                                score[h],
                                z["die"][h, who[h]],
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "bustamiteaudit.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
