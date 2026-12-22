"""Roselite. Spectator calls for a specific teammate to trade.
At most one first crossing per eligible round per threshold and model.
A different teammate's reply is a miss. Report lead to first death and
reply separately. Selected high scores print only in local stdout.
"""

import numpy as np
import pandas as pd
from johannseniteaudit16 import slot
from roselitetrade16 import FILE, development, m, read, targets
from seranditescore16 import e


def main():
    z, _, arms = read(FILE)
    d = development()[0]
    a, _, trade, who, lead, end, dead = targets(z)
    rows = []
    for tag, p in arms.items():
        if "_" not in tag:
            continue
        split, name = tag.split("_")
        r = p[:, 51:]
        candidate = r.argmax(1)
        for task, score, success in (("named", r.max(1), trade & (who == candidate)), ("any", r.sum(1), trade)):
            for cut in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
                i = e.first_crossing(z, score, cut)
                if not len(i):
                    continue
                good = i[success[i]]
                wrong = i[~success[i]]
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        task=task,
                        cut=cut,
                        eligible=len(np.unique(z["r"])),
                        calls=len(i),
                        hits=len(good),
                        false=len(wrong),
                        other=trade[wrong].sum(),
                        no_opener=(a[wrong] == 0).sum(),
                        forecast=score[i].mean(),
                        observed=success[i].mean(),
                        first_s=np.median(lead[good]) / 64 if len(good) else np.nan,
                        reply_s=np.median(end[good]) / 64 if len(good) else np.nan,
                        early=(lead[good] >= 16).sum(),
                        lost=(~z["win"][good]).sum(),
                    )
                )
                if tag == "strict_chain" and cut == 0.3 and task == "named":
                    for group in (good[lead[good] >= 16], wrong[trade[wrong]], wrong[~trade[wrong]]):
                        if not len(group):
                            continue
                        j = group[score[group].argmax()]
                        rec = d.iloc[z["r"][j]]
                        victim = (a[j] - 1) // 5
                        killer = 5 * (victim < 5) + (a[j] - 1) % 5
                        print(
                            rec.pair,
                            rec["map"],
                            rec["round"],
                            z["t"][j],
                            slot(z["u"][j]),
                            "call",
                            slot(candidate[j]),
                            score[j],
                            "opening",
                            (slot(killer), slot(victim), lead[j]) if a[j] else "-",
                            "reply",
                            (slot(who[j]), end[j]) if trade[j] else "-",
                            "actor_win",
                            z["win"][j],
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "roseliteaudit.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
