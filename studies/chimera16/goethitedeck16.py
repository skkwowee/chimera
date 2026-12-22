"""Goethite. Replay shared angles and named surviving trade
forecasts, one call per list per round. Development only.
Trade calls require survival through another 96 ticks or round end.
Keep both the prior and the update visible before revealing results.
"""

import json

import numpy as np
import pandas as pd
from anglesitedeck16 import name
from anglesitedeck16 import page as template
from braunitebridge16 import reserves
from braunitestage16 import CACHE
from braunitestage16 import FILE as FIVE
from goethitefield16 import FILE as FIELD
from goethiteprice16 import FILE as BASE
from goethitescore16 import FILE as ORDER
from smithsonitescore16 import OUT, A, development, gather, sample
from tantaliteprice16 import labels


def page():
    s = template().replace("Anglesite", "Goethite").replace("Who gets the bomb next?", "Who trades and lives?")
    s = s.replace("Pick a player before the plant", "Review the next trade and the contested site")
    s = s.replace("First pickup by 20 s", "Death by five seconds").replace("Plant by 20 s", "Trades the first gun kill")
    s = s.replace("Pick up first and plant", "Trades and survives").replace(" Dashes indicate CT slots.", "")
    return (
        s[: s.index("<p>At wound")]
        + """<p>Pause two seconds after a wound. Take the first alert per round in each list.
Shift calls require a favorite with updated odds at least the threshold above its earlier forecast.
Check the round winner.
Trade calls name a teammate to trade the first unique opposing gun kill in two seconds.
The teammate has another 1.5 seconds from that kill to trade, then must survive 1.5 seconds.
Stop at round end. Damage from other fights may intervene.
Quiet means three seconds without firing and no incoming line now or 250 ms ago.
Shared indicates coverage of a contested approach near the likely site with another ally.
The round update uses this coverage.
Sight and sound are estimates. All forecasts use spectator information.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = sample()
    frame = development()[0].iloc[z["r"]]
    _, lag = labels(z)
    v = gather(FIVE, z, "strict")["first"]
    risk = v[:, 36:46]
    changes = gather(BASE, z, "strict")
    win = changes["pair"]
    old = changes["full"]
    with np.load(ORDER) as cache:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(z[k], cache[k])
        receive = cache["chain_actor"][:, :10]
        kill = cache["chain_survive"][:, :10]
    with np.load(FIELD) as field:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(z[k], field[k])
        share = field["share"]
    pick = kill.argmax(1)
    t = kill[:, :5].sum(1)
    ct = kill[:, 5:].sum(1)
    _, quiet, dist, p = reserves(z)
    groups = []
    results = []
    for kind, cut in [("Shift", 0.025), ("Shift", 0.05), ("Trade", 0.05), ("Trade", 0.12)]:
        gain = kind == "Trade"
        side = pick < 5 if gain else win > 0.5
        top = kill.max(1) if gain else np.maximum(win, 1 - win)
        prior = np.where(side, old, 1 - old)
        sel = np.flatnonzero(top >= cut if gain else top - prior >= cut)
        calls = sel[np.unique(z["r"][sel], return_index=True)[1]]
        rows = []
        leads = []
        n = len(calls)
        hits = 0
        for i in calls[np.argsort(-top[calls])]:
            rec = frame.iloc[i]
            when = z["kill_lag"][i] + z["delay"][i]
            hit = (z["back"][i] == pick[i] and lag[i, pick[i]] > when + 96) if gain else side[i] == z["win"][i]
            if hit:
                hits += 1
                if gain:
                    leads.append(when / 64)
            friends = []
            for j in np.flatnonzero(z["live"][i]):
                x = z["x"][i, 0, j]
                flags = [f"{int(x[5])} HP"]
                if z["kit"][i, j, 0]:
                    flags.append("C4")
                if z["activity"][i, j, 0] < 32:
                    flags.append("Fired")
                if x[14] > 0:
                    flags.append("Flash timer")
                if abs(share[i, j]) > 0.001:
                    flags.append("Shared")
                if quiet[i, j]:
                    flags.append(f"Quiet · {dist[i, j]:.0f} route units")
                hints = [f"Lost at +{lag[i, j] / 64:.2f} s" if lag[i, j] <= 320 else "Survived window"]
                if z["edge"][i, j == A].sum() > 0:
                    hints.append("Hit first")
                if z["hit"][i, j]:
                    hints.append("Took damage first")
                if z["dst"][i] == j:
                    hints.append("First gun death")
                if z["back"][i] == j:
                    hints.append("Traded")
                friends.append(
                    [
                        name(j),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        " · ".join(hints) or "Outside first events",
                        risk[i, j],
                        receive[i, j],
                        kill[i, j],
                    ]
                )
            story = []
            if z["hit"][i].any():
                names = " and ".join(name(A[o]) for o in np.flatnonzero(z["edge"][i]))
                story.append(f"{names} hit {name(z['hit'][i].argmax())} at +{z['lead'][i] / 64:.2f} s")
            else:
                story.append("No unique first recipient")
            if z["src"][i] >= 0:
                story.append(f"{name(z['src'][i])} killed {name(z['dst'][i])} at +{z['kill_lag'][i] / 64:.2f} s")
                if z["trade"][i]:
                    story.append(f"{name(z['back'][i])} traded after {z['delay'][i] / 64:.2f} s")
            story.append(("T" if z["win"][i] else "CT") + " won")
            team = f"Trades and survives · T {t[i]:.1%} · CT {ct[i]:.1%} · Any trade {receive[i].sum():.1%}"
            odds = f"T round odds · Previous {old[i]:.1%} · Updated {win[i]:.1%}"
            story.append(
                "Losses "
                + (
                    " / ".join(f"{name(u)} +{lag[i, u] / 64:.2f} s" for u in np.argsort(lag[i]) if lag[i, u] <= 320)
                    or "none"
                )
            )
            rows.append(
                dict(
                    meta=f"{rec.pair} · {rec['map']} · R{rec['round']} · Tick {z['tick'][i]}",
                    a=name(pick[i]) if gain else ("T" if side[i] else "CT"),
                    b="",
                    pick="Trades and survives" if gain else "Wins round",
                    p=top[i],
                    lines="after the first gun kill" if gain else "updated winner",
                    friends=friends,
                    team=team,
                    odds=odds,
                    result=" · ".join(story),
                    ok=bool(hit),
                )
            )
        assert 0 < hits < n
        avg = top[calls].mean()
        groups.append(dict(name=f"{kind} ≥{cut:.0%}", rows=rows, hits=hits, avg=avg, metric=5))
        for ok in [True, False]:
            q = next(v for v in rows if v["ok"] == ok)
            print(q["meta"], q["a"], round(q["p"], 3), q["team"], q["odds"], q["result"])
        results.append(
            dict(
                kind=kind,
                cut=cut,
                n=n,
                rounds=len(np.unique(z["r"])),
                hits=hits,
                miss=n - hits,
                expected=avg,
                rate=hits / n,
                prior=prior[calls].mean() if not gain else None,
                trade_seconds=np.median(leads) if gain else None,
            )
        )
    path = CACHE / "dueldesk_local" / "goethite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "goethitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
