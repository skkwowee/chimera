"""Wollastonite. At the kill tick, can a recent forecast name the trader?

Only now select the conditional reply head for the observed first
gun kill. Never use that selection at the earlier miss. Keep the
latest preceding miss for each eligible first kill. Break ties by
shooting slot. Exclude a dead killer at this tick. The old forecast
can still name someone who died in the meantime. Compare the oldest
available forecast of this same pair, then change only the cue age.
All time offsets originate at the kill for alert scoring. Development
spectator review only. Eligibility requires a prior miss and uses
the first kill per miss, so results do not cover every kill.
"""

import numpy as np
import pandas as pd
from johannseniteaudit16 import slot
from wollastoniteanswer16 import development, e, g, m, read


def main():
    z, q = read()
    d = development()[0]
    r, t, u = q["r"], q["t"], q["u"]
    at = t + q["lag"]
    victim = (q["first"] - 1) // 5
    killer = (q["first"] - 1) % 5 + 5 * (victim < 5)
    with np.load(m.OUT / "popfire-local.npz") as f:
        rr, tt, _, j, _, kind, _ = f["events"].T
    fall = np.full((len(d), 10), 10**9)
    ok = (kind == 1) & (j >= 0)
    fall[rr[ok], j[ok]] = tt[ok]
    keep = (q["first"] > 0) & (fall[r, killer] > at)
    group = (10 * r + victim) * 10**7 + at
    idx = np.flatnonzero(keep)

    def choose(sign):
        order = idx[np.lexsort((u[idx], sign * t[idx]))]
        return order[np.unique(group[order], return_index=True)[1]]

    last = choose(-1)
    old = choose(1)
    np.testing.assert_array_equal(group[last], group[old])
    for k in ("first", "reply", "delay"):
        np.testing.assert_array_equal(q[k][last], q[k][old])
    frame = d.iloc[r[last]].reset_index(drop=True)
    y = q["reply"][last]
    truth = np.eye(11)[y]
    rows = []
    now = dict(r=r[last], t=at[last])
    print("kills", len(last), "replies", sum(y > 0), "changed", sum(last != old))
    for split in ("strict", "teams", "maps"):
        scores = {}
        for tag in ("paired", "blind", "current", "older"):
            ix = old if tag == "older" else last
            key = "paired" if tag == "older" else tag
            p = q[split + "_" + key][ix, 63:].astype(float)
            prob = p[:, 1:].reshape(-1, 2, 5).sum(1)
            yes = 1 - p[:, 0]
            scores[tag] = np.c_[((truth - p) ** 2).sum(1), (yes - (y > 0)) ** 2]
            if tag != "paired":
                h = np.where(old != last)[0] if tag == "older" else np.arange(len(y))
                g.summarize(
                    rows,
                    frame.iloc[h],
                    "brier",
                    split,
                    "kill",
                    tag + "_vs_paired",
                    ["timed_name", "trade"],
                    scores[tag][h],
                    scores["paired"][h],
                )
            if split != "strict" or tag != "paired":
                continue
            who = prob.argmax(1)
            value = prob.max(1)
            hit = (y > 0) & ((y - 1) % 5 == who)
            for cut in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6):
                i = e.first_crossing(now, value, cut)
                if not len(i):
                    continue
                h = i[hit[i]]
                lead = q["delay"][last[h]] / 64
                rows.append(
                    dict(
                        panel="alerts",
                        split=split,
                        scope="kill",
                        cut=cut,
                        rounds=len(np.unique(now["r"])),
                        calls=len(i),
                        right=len(h),
                        wrong=len(i) - len(h),
                        other=(y[i] > 0).sum() - len(h),
                        forecast=value[i].mean(),
                        observed=hit[i].mean(),
                        median=np.median(lead) if len(lead) else np.nan,
                        usable=(lead >= 0.25).sum(),
                    )
                )
                if cut == 0.4:
                    for flag in (True, False):
                        pool = i[hit[i] == flag]
                        if len(pool):
                            k = pool[value[pool].argmax()]
                            j = last[k]
                            rec = frame.iloc[k]
                            print(
                                rec.pair,
                                rec["map"],
                                rec["round"],
                                at[j],
                                slot(victim[j]),
                                slot(killer[j]),
                                slot(5 * (victim[j] >= 5) + who[k]),
                                value[k],
                                q["delay"][j],
                                q["lag"][j],
                                flag,
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "wollastonitepost.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
