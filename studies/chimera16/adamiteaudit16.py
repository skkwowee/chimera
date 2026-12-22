"""Adamite. First alert per eligible development round. Replay only.
A firearm report in the next eighth of a second in any direction counts.
"""

import numpy as np
import pandas as pd
from adamitefire16 import FILE, development, features, fit, g, m, read, rival
from johannseniteaudit16 import slot
from seranditescore16 import e


def main():
    z, _, _ = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    players = np.c_[z["u"], rival(z)]
    shot, designs = features(z, players)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("old", "cadence", "now", "burst"):
            coarse, fine = designs[name]
            for j, role in enumerate(("shooter", "rival")):
                y = shot[:, j] <= 8
                p = fit(y, cv, coarse[:, j], fine[:, j])
                for cut in (0, 0.5, 0.7, 0.8, 0.9):
                    i = e.first_crossing(z, p, cut)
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
                            eligible=len(np.unique(z["r"])),
                            n=len(i),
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
    pd.DataFrame(rows).to_csv(m.OUT / "adamiteaudit.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
