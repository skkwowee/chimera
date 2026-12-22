"""Vanadinite. Replay calls on the C4 carrier's first death and reply.
Known carrier at the query only. A reply occurs strictly after the
first casualty and by the original two-second deadline. A named call
must identify the correct responder. Slot identity is within round.
"""

import numpy as np
import pandas as pd
from johannseniteaudit16 import slot
from vanadinitescore16 import FILE, development, e, g, inventory, labels, load, m, read, table


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    c4, _ = inventory(z, load(z))
    held = c4.any(1)
    holder = c4.argmax(1)
    v, k, h, trade, lead, end = labels(z)
    ix = np.arange(len(v))
    first = held & (v == holder)
    win = z["win"] == (z["u"] < 5)
    rows = []
    for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        q = table(bank[split])[ix, holder]
        mass = q.sum(1)
        pick = mass[:, 1:].argmax(1)
        for name, p, y in [
            ("no", mass[:, 0], first & ~trade),
            ("yes", mass[:, 1:].sum(1), first & trade),
            ("who", mass[:, 1:].max(1), first & trade & (h == pick)),
            ("pair", q[:, :, 1:].max((1, 2)), first & trade & (q[:, :, 1:].reshape(len(v), 25).argmax(1) == k * 5 + h)),
        ]:
            for cut in (0.25, 0.4, 0.5, 0.65) if name == "no" else (0.025, 0.05, 0.1, 0.15, 0.2, 0.25):
                i = e.first_crossing(z, np.where(held, p, -1), cut)
                if not len(i):
                    continue
                good = i[y[i]]
                leadtime = lead[good] if name == "no" else end[good]
                rows.append(
                    dict(
                        split=split,
                        name=name,
                        cut=cut,
                        eligible=len(np.unique(z["r"][held])),
                        n=len(i),
                        hits=len(good),
                        false=len(i) - len(good),
                        first=first[i].sum(),
                        trade=(first[i] & trade[i]).sum(),
                        forecast=p[i].mean(),
                        rate=y[i].mean(),
                        median_s=np.median(leadtime) / 64 if len(good) else np.nan,
                        first_s=np.median(lead[good]) / 64 if len(good) else np.nan,
                        early=(lead[good] >= 32).sum(),
                        t_wins=win[i].sum(),
                    )
                )
                if split == "strict" and ((name == "who" and cut == 0.15) or (name == "no" and cut == 0.5)):
                    for j in list(good[:2]) + list(good[lead[good] >= 32][:1]) + list(i[~y[i]][:2]):
                        rec = meta.iloc[j]
                        print(
                            name,
                            rec["pair"],
                            rec["map"],
                            rec["round"],
                            z["t"][j],
                            slot(z["u"][j]),
                            slot(holder[j]),
                            slot(pick[j]),
                            round(p[j], 4),
                            v[j],
                            k[j],
                            h[j],
                            trade[j],
                            lead[j],
                            end[j],
                            win[j],
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "vanadiniteaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
