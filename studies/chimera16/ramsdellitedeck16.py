"""Ramsdellite. Spectator replay for previously quiet guns.

Review the first shot by a member of this group. Separately show
which member first damages or trades the killer. A forecasted player
tied for first counts as a correct call here. Track ties separately
since the Brier study splits credit. Development only.
"""

import json

import numpy as np
import pandas as pd
from hausmannitedeck16 import name
from hausmannitedeck16 import page as template
from hausmanniteprice16 import SAVE
from hausmannitescore16 import OUT, development, gather, read
from ramsdelliteonset16 import CACHE, FILE, labels


def page():
    s = template().replace("Hausmannite", "Ramsdellite").replace("Who can trade in time?", "Who fires next?")
    s = s.replace("Review the trade after a gun kill", "Track the rivals who went quiet")
    s = (
        s.replace("Initial trade estimate", "Fires first")
        .replace("Updated trade estimate", "Hits killer first")
        .replace("Trades and survives", "Trades killer")
    )
    return (
        s[: s.index("<p>Each list")]
        + """<p>Start 250 ms after the first reading of a gun kill.
Review living rivals with no gunshots in the last 750 ms. Only their actions count in the three forecasts.
Predict which of them fires first, hits the killer first or trades the killer within the next half second.
The shot could be at anyone. The three predictions can name different players. A tie for first counts as correct.
The lists keep the first threshold crossing in a round. Other players can still shoot.
All information is for spectators. The forecasts do not reveal what a player heard or saw.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = read()
    frame = development()[0].iloc[z["r"]]
    live, times = labels(z)
    q = gather(FILE, z, "strict")["onset"]
    p = q[:, :, :5] + q[:, :, 5:10]
    rates = gather(SAVE, z, "strict")
    groups = []
    results = []
    dt = 16
    tasks = ["Fires", "Hits killer", "Trades"]
    for event, cut in [(0, 0.4), (0, 0.65), (1, 0.25), (2, 0.15)]:
        top = p[:, event].max(1)
        pick = p[:, event].argmax(1)
        sel = np.flatnonzero((z["dt"] == dt) & (top >= cut))
        calls = sel[np.unique(z["r"][sel], return_index=True)[1]]
        rows = []
        leads = []
        n = len(calls)
        hits = ties = 0
        for i in calls[np.argsort(-top[calls])]:
            rec = frame.iloc[i]
            at = times[i].min(1)
            first = (times[i] == at[:, None]) & (at[:, None] <= 32)
            hit = first[event, pick[i]]
            if hit:
                hits += 1
                leads.append(at[event] / 64)
                ties += int(first[event].sum() > 1)
            friends = []
            killer = z["killer"][i]
            offset = 5 if killer < 5 else 0
            for j in np.flatnonzero(live[i]):
                x = z["state"][i, j + offset]
                flags = [f"{int(x[5])} HP"]
                if x[14] > 0:
                    flags.append("Flash timer")
                hint = " · ".join(tasks[k] for k in np.flatnonzero(first[:, j])) or "No first action"
                friends.append(
                    [name(j + offset), " · ".join(flags), x[5] / 100, min(1, x[7] / 10000), hint, *p[i, :, j]]
                )
            story = []
            for k in range(3):
                names = " + ".join(name(j + offset) for j in np.flatnonzero(first[k]))
                label = names + f" at +{at[k] / 64:.3f} s" if names else "none"
                story.append(tasks[k] + " · " + label)
            story.append(("T" if z["win"][i] == (killer < 5) else "CT") + " won")
            team = f"{name(killer)} killed {name(z['victim'][i])} {z['age'][i] / 64:.2f} s ago · Quiet group only"
            side = "T" if killer < 5 else "CT"
            odds = f"{side} round odds · {rates['stage'][i]:.1%}"
            rows.append(
                dict(
                    meta=f"{rec.pair} · {rec['map']} · R{rec['round']} · Tick {z['tick'][i]}",
                    a=name(pick[i] + offset),
                    b="",
                    pick=tasks[event],
                    p=top[i],
                    lines="within 0.50 s",
                    friends=friends,
                    team=team,
                    odds=odds,
                    result=" · ".join(story),
                    ok=bool(hit),
                )
            )
        assert 0 < hits < n
        avg = top[calls].mean()
        groups.append(dict(name=f"{tasks[event]} · ≥{cut:.0%}", rows=rows, hits=hits, avg=avg, metric=5 + event))
        for ok in [True, False]:
            v = next(vv for vv in rows if vv["ok"] == ok)
            print(v["meta"], v["a"], round(v["p"], 3), v["team"], v["odds"], v["result"])
        results.append(
            dict(
                task=tasks[event],
                cut=cut,
                n=n,
                rounds=len(np.unique(z["r"][(z["dt"] == dt) & live.any(1)])),
                hits=hits,
                miss=n - hits,
                ties=ties,
                expected=avg,
                rate=hits / n,
                lead_seconds=np.median(leads),
                early=(np.array(leads) >= 0.25).sum(),
            )
        )
    path = CACHE / "dueldesk_local" / "ramsdellite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "ramsdellitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
