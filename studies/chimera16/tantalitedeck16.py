"""Tantalite. Review five-second death risks, development only.
Use the first crossing per round for either an individual or paired
loss. Lead measures time to first named death, completion to last.
Opposing players may die in unrelated engagements.
"""

import json

import numpy as np
import pandas as pd
from anglesitedeck16 import name
from anglesitedeck16 import page as template
from smithsonitescore16 import OUT, A, B, development, gather, roles, sample
from tantalitefire16 import FILE as ANGLE
from tantaliteprice16 import labels
from tantaliteset16 import FILE as FIVE


def page():
    s = template().replace("Anglesite", "Tantalite").replace("Who gets the bomb next?", "Who falls in five seconds?")
    s = s.replace("Pick a player before the plant", "Review losses around the next fight")
    s = s.replace("First pickup by 20 s", "Death by five seconds").replace(
        "Plant by 20 s", "Takes first gun damage by two seconds"
    )
    s = s.replace("Pick up first and plant", "First gun death by two seconds").replace(" Dashes indicate CT slots.", "")
    return (
        s[: s.index("<p>At wound")]
        + """<p>Pause two seconds after a wound. Take the first alert per round in each list.
Both named players must die by five seconds for a pair hit, even in different fights.
Stop at round end. Include all causes. A side gains when it loses fewer players.
Sight and sound are estimates. All forecasts use spectator information.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = sample()
    frame = development()[0].iloc[z["r"]]
    _, lag = labels(z)
    v = gather(FIVE, z, "strict")["joint"]
    f = gather(ANGLE, z, "strict")["full"]
    risk = v[:, 36:46]
    receive = roles(f[:, :, 0])
    kill = roles(f[:, :, 1:3].sum(2))
    delta = np.arange(36) % 6 - np.arange(36) // 6
    t = v[:, :36][:, delta > 0].sum(1)
    ct = v[:, :36][:, delta < 0].sum(1)
    groups = []
    results = []
    for kind, cut in [("Player", 0.45), ("Player", 0.70), ("Pair", 0.20), ("Pair", 0.40)]:
        pair = kind == "Pair"
        scores = v[:, 46:71] if pair else risk
        idx = scores.argmax(1)
        top = scores.max(1)
        sel = np.flatnonzero(top >= cut)
        calls = sel[np.unique(z["r"][sel], return_index=True)[1]]
        rows = []
        leads = []
        ends = []
        trade = 0
        for i in calls[np.argsort(-top[calls])]:
            rec = frame.iloc[i]
            j = idx[i]
            a, b = (A[j], B[j]) if pair else (j, j)
            hit = max(lag[i, a], lag[i, b]) <= 320
            if hit:
                leads.append(min(lag[i, a], lag[i, b]) / 64)
                ends.append(max(lag[i, a], lag[i, b]) / 64)
                trade += int(z["trade"][i] and {z["src"][i], z["dst"][i]} == {a, b})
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
            team = f"T gains {t[i]:.1%} · CT gains {ct[i]:.1%} · Equal losses {max(0, 1 - t[i] - ct[i]):.1%}"
            odds = f"T win {v[i, 71]:.1%}"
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
                    a=name(a),
                    b=name(b) if pair else "",
                    pick="Falls along with " + name(b) if pair else "Falls",
                    p=top[i],
                    lines="within five seconds",
                    friends=friends,
                    team=team,
                    odds=odds,
                    result=" · ".join(story),
                    ok=bool(hit),
                )
            )
        n = len(rows)
        hits = len(leads)
        assert 0 < hits < n
        avg = top[calls].mean()
        groups.append(dict(name=f"{kind} ≥{cut:.0%}", rows=rows, hits=hits, avg=avg, metric=5))
        for ok in [True, False]:
            q = next(v for v in rows if v["ok"] == ok)
            print(q["meta"], q["a"], q["b"], round(q["p"], 3), q["team"], q["odds"], q["result"])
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
                median=np.median(leads),
                complete=np.median(ends),
                one=(np.array(leads) >= 1).sum(),
                traded=trade if pair else None,
            )
        )
    path = OUT / "dueldesk_local" / "tantalite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "tantalitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
