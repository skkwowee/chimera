"""Akaganeite. Audit per-player forecasts of the next source of damage.

First qualifying reading per round in each list, sampled 250 ms
after the initial post-kill clock. A pair call predicts the first
source for one recipient. Other players' fights do not interrupt
that sequence. Any tied source counts here. Death calls require
the named player to die by opposing gunfire. Development only.
"""

import json

import numpy as np
import pandas as pd
from akaganeitelink16 import OUT, PRICE, TEMPO, development, injury, person, read, selected
from ferberitedeck16 import name
from ferberitedeck16 import page as template
from ferberiteduel16 import CACHE, local, times


def page():
    s = template().replace("Ferberite", "Akaganeite").replace("Who gets the next kill?", "Who takes damage?")
    s = s.replace("Review both sides of a fight", "Check each player after a kill")
    s = (
        s.replace("Next gun kill", "Takes gun damage")
        .replace("Next gun death", "Dies to gunfire")
        .replace("Kills and survives", "Wounded without gun death")
    )
    s = s.replace("Gold marks the predicted pair.", "Gold marks the selected players.")
    return (
        s[: s.index("<p>Review the first")]
        + """<p>Start 250 ms after the initial reading. For each recipient,
predict the first opponent to cause gun damage before 1.5 seconds from the initial kill. A tie counts if the
named source is among the first. An earlier hit on someone else does not count against the call.
Death asks which player will die to gunfire during the window, regardless of killer.
Wounded excludes opposing gun deaths, but a player can die from another cause.
Each list keeps the first qualifying call per round. These forecasts use spectator data.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = read()
    m = z["dt"] == 16
    ix = np.flatnonzero(m)
    frame = development()[0].iloc[z["r"][m]]
    slots = local(z)[m]
    y, t, hp = injury(z)
    actual = person(y[m])
    t = t[m]
    hp = hp[m]
    death = times(z)[m, 1].reshape(-1, 2, 5, 5)
    dead = np.concatenate([death[:, 1].min(2), death[:, 0].min(1)], 1)
    np.testing.assert_array_equal(dead < 999, actual["lost"] > 0)
    pred = person(selected(TEMPO, z, "strict", m, ["tempo"])["tempo"])
    odds = selected(PRICE, z, "strict", m, ["ferberite"])["ferberite"]
    groups = []
    results = []
    for kind, cut in [("Pair", 0.45), ("Pair", 0.65), ("Death", 0.40), ("Wounded", 0.2)]:
        if kind == "Pair":
            score = pred["source"][:, :, :5].reshape(len(ix), 50)
        else:
            score = pred["lost" if kind == "Death" else "wound"]
        top = score.max(1)
        which = score.argmax(1)
        sel = np.flatnonzero(top >= cut)
        calls = sel[np.unique(z["r"][ix[sel]], return_index=True)[1]]
        rows = []
        leads = []
        hits = ties = 0
        for i in calls[np.argsort(-top[calls])]:
            a = ix[i]
            rec = frame.iloc[i]
            killer = z["killer"][a]
            dst = which[i] // 5 if kind == "Pair" else which[i]
            target = name(slots[i, dst])
            sources = np.flatnonzero(actual["source"][i, dst, :5] > 0)
            if kind == "Pair":
                src = which[i] % 5 + 5 * (dst < 5)
                hit = which[i] % 5 in sources
                header = name(slots[i, src])
                pick = "Hits " + target
                ties += int(hit and len(sources) > 1)
            else:
                hit = bool(actual["lost" if kind == "Death" else "wound"][i, dst])
                header = target
                pick = "Dies to gunfire" if kind == "Death" else "Wounded"
            if hit:
                hits += 1
                leads.append((dead[i, dst] if kind == "Death" else t[i, dst]) / 64)
            friends = []
            story = []
            for r, j in enumerate(slots[i]):
                x = z["state"][a, j]
                if x[5] <= 0:
                    continue
                flags = [f"{int(x[5])} HP"]
                if j == killer:
                    flags.append("Initial killer")
                if x[14] > 0:
                    flags.append("Flash timer")
                hint = "No gun damage"
                if t[i, r] < 999:
                    names = " + ".join(
                        name(slots[i, k + 5 * (r < 5)]) for k in np.flatnonzero(actual["source"][i, r, :5] > 0)
                    )
                    hint = f"{names} at +{t[i, r] / 64:.3f} s"
                    if dead[i, r] < 999:
                        hint += f" · Gun death +{dead[i, r] / 64:.3f} s"
                    else:
                        hint += f" · Lost {int(hp[i, r])} gun HP"
                if r == dst:
                    story.append(f"{target} · " + hint)
                friends.append(
                    [
                        name(j),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        hint,
                        pred["contact"][i, r],
                        pred["lost"][i, r],
                        pred["wound"][i, r],
                    ]
                )
            story.append(("T" if z["win"][a] == (killer < 5) else "CT") + " won")
            team = f"{name(killer)} killed {name(z['victim'][a])} {z['age'][a] / 64:.2f} s ago"
            side = "T" if killer < 5 else "CT"
            rate = f"{side} round estimate · {odds[i]:.1%}"
            rows.append(
                dict(
                    meta=f"{rec.pair} · {rec['map']} · R{rec['round']} · Tick {z['tick'][a]}",
                    a=header,
                    b=target,
                    pick=pick,
                    p=top[i],
                    lines=f"within {(96 - z['age'][a]) / 64:.2f} s",
                    friends=friends,
                    team=team,
                    odds=rate,
                    result=" · ".join(story),
                    ok=bool(hit),
                )
            )
        n = len(rows)
        assert 0 < hits < n
        avg = top[calls].mean()
        groups.append(
            dict(
                name=f"{kind} · ≥{cut:.0%}",
                rows=rows,
                hits=hits,
                avg=avg,
                metric={"Pair": 5, "Death": 6, "Wounded": 7}[kind],
            )
        )
        for ok in [True, False]:
            v = next(vv for vv in rows if vv["ok"] == ok)
            print(kind, v["meta"], v["a"], v["b"], round(v["p"], 3), v["team"], v["odds"], v["result"])
        results.append(
            dict(
                task=kind,
                cut=cut,
                n=n,
                rounds=len(np.unique(z["r"][m])),
                hits=hits,
                miss=n - hits,
                ties=ties,
                expected=avg,
                rate=hits / n,
                lead_seconds=np.median(leads),
                early=(np.array(leads) >= 0.25).sum(),
            )
        )
    path = CACHE / "dueldesk_local" / "akaganeite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "akaganeitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
