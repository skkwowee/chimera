"""Audit actual replay lead and failure modes at fixed selection budgets."""

import numpy as np
import pandas as pd
from crocoiteeuclasescore16 import EARLY, FILE, NET, OUT, group, models


def main():
    rows = []
    with np.load(FILE) as a, np.load(NET) as f, np.load(EARLY) as b:
        for split in ("strict", "teams", "maps"):
            for goal in ("fresh", "clear"):
                pp = models(a, b, split, goal)
                for mode in ("event", "general", "early_model"):
                    for role in ("pair", "killer", "victim"):
                        p = pp[mode]
                        y = a[goal]
                        idx = f["u" if role == "killer" else "v"].reshape(-1, 40)
                        rank = p if role == "pair" else group(p, idx)
                        pick = rank.argmax(1)
                        include = pick[:, None] == (np.arange(40) if role == "pair" else idx)
                        hit = (y * include).sum(1)
                        lag = np.minimum(a["lag"], a["first"]) if goal == "clear" else a["lag"]
                        for budget in (50, 100, 200):
                            take = np.argsort(-rank.max(1), kind="stable")[:budget]
                            win = take[hit[take] > 0]
                            j = (y * include)[win].argmax(1)
                            when = lag[win, j]
                            time = a["time"][win, j]
                            rows.append(
                                dict(
                                    split=split,
                                    goal=goal,
                                    mode=mode,
                                    role=role,
                                    budget=budget,
                                    coverage=budget / len(rank),
                                    forecast=rank.max(1)[take].mean(),
                                    precision=hit[take].mean(),
                                    alarms=budget - len(win),
                                    traded=(a["trade"][win, j] > 0).sum(),
                                    lead=(np.median(when) - 32) / 64 if len(win) else np.nan,
                                    kill_lead=(np.median(time) - 32) / 64 if len(win) else np.nan,
                                )
                            )
                            if (budget, role, split, goal, mode) == (100, "killer", "strict", "clear", "event"):
                                for t in [*win[:4], *take[hit[take] == 0][:4]]:
                                    h = (y * include)[t].argmax() if hit[t] else (p * include)[t].argmax()
                                    print(
                                        t,
                                        pick[t],
                                        rank[t].max(),
                                        hit[t],
                                        a["first"][t, h],
                                        a["lag"][t, h],
                                        a["time"][t, h],
                                        a["trade"][t, h],
                                        a["time"][t].min(),
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasereview.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
