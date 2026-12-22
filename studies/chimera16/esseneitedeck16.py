"""Esseneite. Spectator review from the actual kill tick.

First case per list and round. The source hints refer only to
gun damage between the earlier pause and the new kill inclusive.
Review the answer separately. Never present this as player advice.
"""

import json

import numpy as np
import pandas as pd
from akaganeitedeck16 import CACHE, name
from akaganeitedeck16 import page as template
from esseneitepost16 import OUT, development, fit, read, sample


def page():
    s = template().replace("Akaganeite", "Esseneite").replace("Who takes damage?", "Will the killer be traded?")
    s = s.replace("Check each player after a kill", "Compare estimates at the kill tick")
    s = s.replace("Takes gun damage", "Earlier equipment").replace("Dies to gunfire", "Updated health")
    s = s.replace("Wounded without gun death", "Damage source")
    return (
        s[: s.index("<p>Start 250")]
        + """<p>The kill has already happened. A trade needs an opposing gun kill
of this player within the next 1.5 seconds and before round end. All three estimates know who killed whom.
The second adds updated health and incoming damage. The third also separates injury from the victim and other
opponents, including those still alive. Each list retains the first qualifying call per round.
Spectator review only. Damage records do not prove what anyone noticed.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    x, a = sample(read())
    s, frame, p = next(fit(development()[0], x, a))
    assert s == "strict"
    groups = []
    results = []
    score = p["alive"][:, 0]
    for kind, cut, h in [
        ("Recent opponent", 0.0, a["recent"]),
        ("Trade", 0.30, score >= 0.3),
        ("Trade", 0.5, score >= 0.5),
    ]:
        sel = np.flatnonzero(h)
        calls = sel[np.unique(a["r"][sel], return_index=True)[1]]
        rows = []
        leads = []
        hits = 0
        for i in calls[np.argsort(-score[calls])]:
            rec = frame.iloc[i]
            header = name(a["by"][i])
            target = name(a["victim"][i])
            ok = bool(a["trade"][i])
            if ok:
                hits += 1
                leads.append(a["lead"][i] / 64)
            origin = (
                "Surviving opponent"
                if a["recent"][i]
                else "Other opponent"
                if a["other"][i]
                else "Victim"
                if a["own"][i]
                else "No opposing gun injury"
            )
            flags = f"{origin} · Lookback {a['delay'][i] / 64:.3f} s"
            hint = f"Traded at +{a['lead'][i] / 64:.3f} s" if ok else "No qualifying gun trade"
            if a["match"][i]:
                hint += " · Same opponent who hit the killer earlier"
            friends = [
                [
                    header,
                    flags,
                    x["health"][i, -3],
                    min(1, x["start"][i, -1] * 0.45),
                    hint,
                    p["start"][i, 0],
                    p["health"][i, 0],
                    score[i],
                ]
            ]
            side = "T" if a["by"][i] < 5 else "CT"
            story = hint + (" · Killer’s team won" if a["win"][i] else " · Killer’s team lost")
            rows.append(
                dict(
                    meta=f"{rec.pair} · {rec['map']} · R{rec['round']} · Tick {a['tick'][i]}",
                    a=header,
                    b=target,
                    pick="is traded",
                    p=score[i],
                    lines="within 1.50 s",
                    friends=friends,
                    team=header + " killed " + target,
                    odds=f"{side} win estimate {p['alive'][i, 1]:.0%}",
                    result=story,
                    ok=ok,
                )
            )
        n = len(rows)
        assert 0 < hits < n
        avg = score[calls].mean()
        groups.append(dict(name=kind + (f" · ≥{cut:.0%}" if cut else ""), rows=rows, hits=hits, avg=avg, metric=7))
        for ok in [True, False]:
            v = next(vv for vv in rows if vv["ok"] == ok)
            print(kind, v["meta"], v["team"], round(v["p"], 3), v["result"])
        results.append(
            dict(
                task=kind,
                cut=cut,
                n=n,
                rounds=len(np.unique(a["r"])),
                hits=hits,
                miss=n - hits,
                expected=avg,
                rate=hits / n,
                lead_seconds=np.median(leads),
            )
        )
    path = CACHE / "dueldesk_local" / "esseneite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "esseneitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
