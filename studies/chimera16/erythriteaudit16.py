"""Erythrite. Forecast thinning to a 1v1, equal exchanges and wipes.
Score the roster at two seconds or round end. A one-for-one need not
be a trade. Lead to the last required death for correct calls. Compare
the joint distribution with its product of marginal counts.
"""

import numpy as np
import pandas as pd
from erythriteprice16 import FILE, development, g, law, m, read, roster
from johannseniteaudit16 import slot
from seranditenet16 import bounds
from seranditescore16 import e


def main():
    z, _, arms = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    _, us, them, a, b = roster(z)
    left = bounds(d, z)
    die = z["die"]
    last = np.where((die <= 128) & z["live"], die, 0).max(1)
    x, y = np.indices((6, 6)).reshape(2, -1)
    rows = []
    for split in ("strict", "teams", "maps"):
        p = law(arms[split + "_split"], z).reshape(-1, 6, 6)
        q = p.sum(1)[:, None, :] * p.sum(2)[:, :, None]
        for task, ok, mask in [
            ("duel", us + them > 2, (us[:, None] - x == 1) & (them[:, None] - y == 1)),
            ("one_each", np.ones(len(us), bool), np.broadcast_to((x == 1) & (y == 1), (len(us), 36))),
            ("wipe", them > 1, them[:, None] == y),
        ]:
            eligible = np.flatnonzero(ok)
            rounds = len(np.unique(z["r"][eligible]))
            event = mask[np.arange(len(us)), 6 * a + b]
            scores = {tag: (mass.reshape(-1, 36) * mask).sum(1) for tag, mass in (("joint", p), ("product", q))}
            for name, i in (("all", eligible), ("first", e.first_crossing(z, ok.astype(float), 1))):
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "brier",
                    split,
                    name,
                    task,
                    ["risk"],
                    ((scores["product"] - event) ** 2)[i, None],
                    ((scores["joint"] - event) ** 2)[i, None],
                )
            for tag, v in scores.items():
                for cut in (0.1, 0.2, 0.35, 0.5):
                    i = e.first_crossing(z, v * ok, cut)
                    if not len(i):
                        continue
                    good = i[event[i]]
                    rows.append(
                        dict(
                            panel="calls",
                            split=split,
                            scope=tag,
                            design=task,
                            n=len(i),
                            rounds=rounds,
                            hits=len(good),
                            false=len(i) - len(good),
                            forecast=v[i].mean(),
                            observed=event[i].mean(),
                            cut=cut,
                            lead=np.median(last[good]) / 64 if len(good) else np.nan,
                            active=(left[good] > 128).sum(),
                            early=(last[good] >= 32).sum(),
                        )
                    )
                    if tag == "joint" and task == "duel" and cut == 0.35 and split == "strict":
                        for group in (good[(last[good] >= 32) & (left[good] > 128)], i[~event[i]]):
                            if not len(group):
                                continue
                            j = group[v[group].argmax()]
                            rec = meta.iloc[j]
                            print(
                                rec.pair,
                                rec["map"],
                                rec["round"],
                                z["t"][j],
                                slot(z["u"][j]),
                                v[j],
                                us[j],
                                them[j],
                                a[j],
                                b[j],
                                last[j],
                                left[j],
                                z["win"][j],
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "erythriteaudit.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
