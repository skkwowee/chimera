"""Adamite. First alert per rival activity stratum per round. Replay only.
A firearm report in the next eighth of a second in any direction counts.
"""

import numpy as np
import pandas as pd
from adamitefire16 import FILE, development, features, fit, g, k, m, read, rival
from johannseniteaudit16 import slot
from seranditescore16 import e


def main():
    z, _, _ = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    players = np.c_[z["u"], rival(z)]
    shot, designs = features(z, players)
    clock = (100 * z["r"] + players[:, 1]) * 10**7 + z["t"]
    reports = k.events()["shot"]
    j = np.searchsorted(reports, clock, side="right") - 1
    age = np.where(j >= 0, clock - reports[j.clip(min=0)], 999)
    masks = dict(same=age == 0, active=(age > 0) & (age <= 8), recent=(age > 8) & (age <= 32), quiet=age > 32)
    assert (sum(masks.values()) == 1).all()
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("old", "cadence", "now", "burst"):
            coarse, fine = designs[name]
            for role, mask in masks.items():
                j = 1
                y = shot[:, j] <= 8
                p = fit(y, cv, coarse[:, j], fine[:, j])
                for cut in (-1, 0, 0.25, 0.5, 0.7):
                    i = np.flatnonzero(mask) if cut < 0 else e.first_crossing(z, np.where(mask, p, -1), cut)
                    if not len(i):
                        continue
                    good = i[y[i]]
                    lead = shot[good, j] / 64
                    rows.append(
                        dict(
                            split=split,
                            name=name,
                            role=role,
                            cut=cut,
                            eligible=len(np.unique(z["r"][mask])),
                            n=len(i),
                            brier=((p[i] - y[i]) ** 2).mean(),
                            hits=len(good),
                            false=len(i) - len(good),
                            forecast=p[i].mean(),
                            rate=y[i].mean(),
                            median_seconds=np.median(lead) if len(lead) else np.nan,
                        )
                    )
                    if name == "burst" and split == "strict" and cut == 0.7:
                        for ix in list(good[:2]) + list(i[~y[i]][:2]):
                            rec = meta.iloc[ix]
                            print(
                                role,
                                rec["pair"],
                                rec["map"],
                                rec["round"],
                                z["t"][ix],
                                slot(z["u"][ix]),
                                slot(players[ix, j]),
                                p[ix],
                                shot[ix, j],
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "adamitequiet.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
