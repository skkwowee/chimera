"""Linarite. Spectator calls for a living teammate to trade and survive two more seconds or round end.
At most one first crossing per eligible round per threshold and model.
A different teammate's reply is a miss. Report lead to first death and
reply separately. Selected high scores print only in local stdout.
"""

import numpy as np
import pandas as pd
from johannseniteaudit16 import slot
from linaritescore16 import FILE, development, labels, m, read
from seranditescore16 import e


def main():
    z, _, arms = read(FILE)
    d = development()[0]
    a, b, trade, who, lead, end, dead, fall = labels(z)
    alive = (b > 0) & ~fall
    rows = []
    for tag, p in arms.items():
        if "_" not in tag:
            continue
        split, name = tag.split("_")
        r = p[:, :10] - p[:, 10:]
        candidate = r.argmax(1)
        for task, score, success in (("named", r.max(1), alive & (who == candidate)), ("any", r.sum(1), alive)):
            for cut in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3):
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
                        replies=trade[wrong].sum(),
                        fell=fall[wrong].sum(),
                        no_opener=(a[wrong] == 0).sum(),
                        forecast=score[i].mean(),
                        observed=success[i].mean(),
                        first_s=np.median(lead[good]) / 64 if len(good) else np.nan,
                        reply_s=np.median(end[good]) / 64 if len(good) else np.nan,
                        early=(lead[good] >= 16).sum(),
                        lost=(~z["win"][good]).sum(),
                    )
                )
                if tag == "strict_remaining" and cut == 0.15 and task == "named":
                    for group in (
                        good[lead[good] >= 16],
                        wrong[fall[wrong] & (candidate[wrong] == who[wrong])],
                        wrong[~trade[wrong]],
                    ):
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
                            "fall_tick_delta",
                            z["die"][j, candidate[j]],
                            "actor_win",
                            z["win"][j],
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "linariteaudit.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
