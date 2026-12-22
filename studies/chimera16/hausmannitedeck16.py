"""Hausmannite. Review the changing trade forecast, development only.

One alert per round for each clock and threshold. Show the initial,
current and surviving response probabilities without disclosing the
outcome. All panels are for offline spectators.
"""

import json

import numpy as np
import pandas as pd
from anglesitedeck16 import name
from anglesitedeck16 import page as template
from braunitestage16 import CACHE
from hausmanniteprice16 import SAVE
from hausmannitescore16 import FILE, OUT, decode, development, gather, read


def page():
    s = template().replace("Anglesite", "Hausmannite").replace("Who gets the bomb next?", "Who can trade in time?")
    s = s.replace("Pick a player before the plant", "Review the trade after a gun kill")
    s = s.replace("First pickup by 20 s", "Initial trade estimate").replace("Plant by 20 s", "Updated trade estimate")
    s = s.replace("Pick up first and plant", "Trades and survives").replace(" Dashes indicate CT slots.", "")
    s = s.replace("C4 marks the current holder.", "Gold marks the forecast player.")
    return (
        s[: s.index("<p>At wound")]
        + """<p>Each list keeps the first qualifying call in a round.
Start zero to seven ticks after the kill. Check again 250 or 500 ms later if the killer and a rival remain alive.
Name the teammate who trades the killer within 1.5 seconds of the original death.
Survival adds another 1.5 seconds from the trade, ending at round end if earlier.
The round odds refer to the killer's side. Only surviving potential traders are shown.
Sight and sound are estimates. All forecasts use spectator information.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = read()
    frame = development()[0].iloc[z["r"]]
    v = decode(gather(FILE, z, "strict")["stage"])
    rates = gather(SAVE, z, "strict")
    top = v["actor"][:, :5].max(1)
    pick = v["actor"][:, :5].argmax(1)
    groups = []
    results = []
    for dt, cut in [(16, 0.20), (16, 0.40), (32, 0.20), (32, 0.40)]:
        sel = np.flatnonzero((z["dt"] == dt) & (top >= cut))
        calls = sel[np.unique(z["r"][sel], return_index=True)[1]]
        rows = []
        leads = []
        n = len(calls)
        hits = 0
        for i in calls[np.argsort(-top[calls])]:
            rec = frame.iloc[i]
            hit = pick[i] == z["trader"][i]
            if hit:
                hits += 1
                leads.append(z["trade"][i] / 64)
            friends = []
            killer = z["killer"][i]
            offset = 5 if killer < 5 else 0
            old = z["anchor"][i]
            for j in np.flatnonzero(z["live"][i]):
                x = z["state"][i, j + offset]
                flags = [f"{int(x[5])} HP"]
                if x[14] > 0:
                    flags.append("Flash timer")
                if z["base"][i, j, 39] > 0.5:
                    flags.append("Recent fire")
                hint = "No trade"
                if z["trader"][i] == j:
                    hint = "Traded and survived" if z["safe"][i] == j else "Traded and fell"
                friends.append(
                    [
                        name(j + offset),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        hint,
                        v["actor"][old, j],
                        v["actor"][i, j],
                        v["survive"][i, j],
                    ]
                )
            story = []
            if z["trader"][i] != 5:
                saved = z["safe"][i] != 5
                story.append(f"{name(z['trader'][i] + offset)} traded at +{z['trade'][i] / 64:.3f} s")
                story.append("Survived window" if saved else "Fell within 1.5 s")
            else:
                story.append("No trade")
            if z["double"][i]:
                story.append(f"{name(killer)} killed again at +{z['second'][i] / 64:.3f} s")
            story.append(("T" if z["win"][i] == (killer < 5) else "CT") + " won")
            team = (
                f"{name(killer)} killed {name(z['victim'][i])} {z['age'][i] / 64:.2f} s ago"
                + f" · Any trade {v['traded'][i]:.1%}"
            )
            side = "T" if killer < 5 else "CT"
            odds = f"{side} round odds · Initial {rates['early'][i]:.1%} · Updated {rates['stage'][i]:.1%}"
            rows.append(
                dict(
                    meta=f"{rec.pair} · {rec['map']} · R{rec['round']} · Tick {z['tick'][i]}",
                    a=name(pick[i] + offset),
                    b="",
                    pick="Trades",
                    p=top[i],
                    lines=f"within {(96 - z['age'][i]) / 64:.2f} s",
                    friends=friends,
                    team=team,
                    odds=odds,
                    result=" · ".join(story),
                    ok=bool(hit),
                )
            )
        assert 0 < hits < n
        avg = top[calls].mean()
        groups.append(dict(name=f"{dt / 64:.2f} s · ≥{cut:.0%}", rows=rows, hits=hits, avg=avg, metric=6))
        for ok in [True, False]:
            q = next(vv for vv in rows if vv["ok"] == ok)
            print(q["meta"], q["a"], round(q["p"], 3), q["team"], q["odds"], q["result"])
        results.append(
            dict(
                delay=dt,
                cut=cut,
                n=n,
                rounds=len(np.unique(z["r"][z["dt"] == dt])),
                hits=hits,
                miss=n - hits,
                expected=avg,
                rate=hits / n,
                prior=v["actor"][z["anchor"][calls], pick[calls]].mean(),
                trade_seconds=np.median(leads),
                early=(np.array(leads) >= 0.5).sum(),
            )
        )
    path = CACHE / "dueldesk_local" / "hausmannite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "hausmannitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
