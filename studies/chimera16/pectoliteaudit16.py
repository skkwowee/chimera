"""Pectolite. Earliest spectator alert for a named first casualty per
eligible round. Sort simultaneous calls by confidence. A different
casualty is a miss even if the named player dies a moment later.
"""

import numpy as np
import pandas as pd
from johannseniteaudit16 import slot
from pectolitegun16 import FILE
from pectolitescore16 import development, e, labels, m, read


def main():
    z, _, arms = read(FILE)
    d = development()[0]
    first, dead = labels(z)
    rows = []
    for tag, p in arms.items():
        if "_" not in tag:
            continue
        split, name = tag.split("_")
        scores = p[:, 1:11]
        score = scores.max(1)
        who = scores.argmax(1)
        hit = first == who + 1
        for cut in (0.2, 0.35, 0.5, 0.65, 0.8):
            i = e.first_crossing(z, score, cut)
            good = i[hit[i]]
            bad = i[~hit[i]]
            lead = z["die"][good, who[good]] / 64
            assert (lead > 0).all() and (lead <= 1).all()
            rows.append(
                dict(
                    split=split,
                    name=name,
                    cut=cut,
                    rounds=len(np.unique(z["r"])),
                    calls=len(i),
                    hits=len(good),
                    false=len(bad),
                    other=(first[bad] > 0).sum(),
                    later=dead[bad, who[bad]].sum(),
                    forecast=score[i].mean(),
                    observed=hit[i].mean(),
                    median_s=np.median(lead),
                    usable=(lead >= 0.25).sum(),
                )
            )
            if tag == "strict_ready" and cut == 0.5:
                for group in [good[lead >= 0.25], bad[first[bad] > 0], bad[first[bad] == 0]]:
                    if not len(group):
                        continue
                    j = group[score[group].argmax()]
                    rec = d.iloc[z["r"][j]]
                    print(
                        rec.pair,
                        rec["map"],
                        rec["round"],
                        z["t"][j],
                        slot(z["u"][j]),
                        "forecast",
                        slot(who[j]),
                        score[j],
                        "observed",
                        slot(first[j] - 1) if first[j] else "-",
                        z["die"][j, first[j] - 1] if first[j] else "-",
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "pectoliteaudit.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
