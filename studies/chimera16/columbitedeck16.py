"""Columbite. Replay the first large round price changes or net loss
advantage forecasts, one call per list per round. Development only.
Direction means the team losing fewer players over five seconds.
Keep both the prior and the update visible before revealing results.
"""

import json

import numpy as np
import pandas as pd
from anglesitedeck16 import name
from anglesitedeck16 import page as template
from columbitecompare16 import FILE as FIVE
from smithsonitescore16 import OUT, A, development, gather, roles, sample
from tantalitefire16 import FILE as ANGLE
from tantaliteprice16 import labels


def page():
    s = template().replace("Anglesite", "Columbite").replace("Who gets the bomb next?", "Who gains from this fight?")
    s = s.replace("Pick a player before the plant", "Review the next exchange and the round")
    s = s.replace("First pickup by 20 s", "Death by five seconds").replace(
        "Plant by 20 s", "Takes first gun damage by two seconds"
    )
    s = s.replace("Pick up first and plant", "First gun death by two seconds").replace(" Dashes indicate CT slots.", "")
    return (
        s[: s.index("<p>At wound")]
        + """<p>Pause two seconds after a wound. Take the first alert per round in each list.
Shift calls require a favorite with updated odds at least the threshold above its earlier forecast.
Check the round winner. Gain calls require fewer losses. Ties miss.
Stop at round end. Include all causes. A side gains when it loses fewer players.
Sight and sound are estimates. All forecasts use spectator information.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = sample()
    frame = development()[0].iloc[z["r"]]
    _, lag = labels(z)
    v = gather(FIVE, z, "strict")["deep"]
    f = gather(ANGLE, z, "strict")["full"]
    risk = v[:, 36:46]
    with np.load(OUT / "columbiteblend-win-local.npz") as bank:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(bank[k], z[k])
        win = bank["sum"]
        old = bank["joint"]
    death = lag <= 320
    receive = roles(f[:, :, 0])
    kill = roles(f[:, :, 1:3].sum(2))
    delta = np.arange(36) % 6 - np.arange(36) // 6
    t = v[:, :36][:, delta > 0].sum(1)
    ct = v[:, :36][:, delta < 0].sum(1)
    groups = []
    results = []
    for kind, cut in [("Shift", 0.05), ("Shift", 0.10), ("Gain", 0.45), ("Gain", 0.65)]:
        gain = kind == "Gain"
        side = t > ct if gain else win > 0.5
        top = np.maximum(t, ct) if gain else np.maximum(win, 1 - win)
        prior = np.where(side, old, 1 - old)
        sel = np.flatnonzero(top >= cut if gain else top - prior >= cut)
        calls = sel[np.unique(z["r"][sel], return_index=True)[1]]
        rows = []
        leads = []
        n = len(calls)
        hits = 0
        for i in calls[np.argsort(-top[calls])]:
            rec = frame.iloc[i]
            diff = int(death[i, 5:].sum()) - int(death[i, :5].sum())
            hit = (diff > 0 if side[i] else diff < 0) if gain else side[i] == z["win"][i]
            if hit:
                hits += 1
                if gain:
                    leads.append(lag[i].min() / 64)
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
                    a="T" if side[i] else "CT",
                    b="",
                    pick="Gains" if gain else "Wins round",
                    p=top[i],
                    lines="within five seconds" if gain else "updated winner",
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
                first_loss=np.median(leads) if gain else None,
            )
        )
    path = OUT / "dueldesk_local" / "columbite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "columbitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
