"""Johannsenite. First alert per round, highest score on ties.

Development spectator forecasts only. Match first death against
the most likely individual killer, giving no credit for another
player securing that kill. Also score any death at a separate
threshold. Report seconds to event among successes. Replay examples
print only to a local log. Slots are one based within each team.
"""

import numpy as np
import pandas as pd
from johannsenitenet16 import FILE, development, e, m


def slot(q):
    return ("CT" if q >= 5 else "T") + str(1 + q % 5)


def main():
    d = development()[0]
    with np.load(FILE) as f:
        z = dict(f)
    rows = []
    for arm in ("blind", "named", "support", "move"):
        v = z["strict_" + arm][:, :28].reshape(-1, 4, 7)
        for task, col in (("killer", 3), ("victim", 2), ("death", 3)):
            p = v[:, col, 1:6]
            who = p.argmax(1) + 1
            obs = z["y"][:, col]
            score = 1 - v[:, col, 0] if task == "death" else p.max(1)
            hit = (obs > 0) if task == "death" else (obs == who)
            for scope, valid in (("all", np.ones(len(p), bool)), ("after", z["first"])):
                n = len(np.unique(z["r"][valid]))
                for cut in (0.15, 0.25, 0.35, 0.5, 0.65):
                    i = e.first_crossing(z, score * valid, cut)
                    if not len(i):
                        continue
                    successes = i[hit[i]]
                    lead = z["times"][successes, col] / 64
                    rows.append(
                        dict(
                            arm=arm,
                            scope=scope,
                            task=task,
                            cut=cut,
                            rounds=n,
                            calls=len(i),
                            hits=len(successes),
                            false=len(i) - len(successes),
                            other=((obs[i] > 0) & ~hit[i]).sum(),
                            rate=hit[i].mean(),
                            forecast=score[i].mean(),
                            lead=np.median(lead) if len(lead) else np.nan,
                            usable=(lead >= 0.25).sum(),
                            win=z["win"][i].mean(),
                        )
                    )
                    if arm == "support" and task == "killer" and scope == "after" and cut == 0.35:
                        for flag in (True, False):
                            subset = i[hit[i] == flag]
                            if not len(subset):
                                continue
                            j = subset[score[subset].argmax()]
                            rec = d.iloc[z["r"][j]]
                            u = z["u"][j]
                            print(
                                rec.pair,
                                rec["map"],
                                rec["round"],
                                z["t"][j],
                                slot(u),
                                slot(5 * (u < 5) + who[j] - 1),
                                score[j],
                                flag,
                                obs[j],
                                z["times"][j, col],
                            )
    df = pd.DataFrame(rows)
    df.to_csv(m.OUT / "johannseniteaudit.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
