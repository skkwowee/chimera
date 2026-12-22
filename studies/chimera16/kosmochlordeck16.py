"""Kosmochlor. Forecast a gun death and the teammate who answers.

Use the first alarm per round per list. No knowledge of a true
death, kill identity, reply or delay at selection. Position and
estimated readiness are spectator observations. Development only.
"""

import json

import numpy as np
import pandas as pd
from akaganeitedeck16 import CACHE, local, name
from akaganeitedeck16 import page as template
from hedenbergiteprice16 import baseline
from kosmochlorscore16 import FILE, OPP, OUT, development, labels, models, read, support
from riebeckiteready16 import KIT


def page():
    s = template().replace("Akaganeite", "Kosmochlor").replace("Who takes damage?", "Who will answer the kill?")
    s = s.replace("Check each player after a kill", "Look for a possible trade")
    s = s.replace("Takes gun damage", "Gun death").replace("Dies to gunfire", "Teammate answers")
    s = s.replace("Wounded without gun death", "Exact three players")
    return (
        s[: s.index("<p>Start 250")]
        + """<p>Start with the player at risk. Reply requires their gun death by the original
kill plus 1.5 seconds and a teammate gun-killing the finisher strictly later within another 1.5 seconds.
Exact also requires both named shooters. Covered requires the predicted teammate to have an estimated line
to the predicted finisher now. Elsewhere requires no such line for that teammate.
A line requires an open unflashed probe within 45 degrees and a gun estimated ready in 125 ms.
Round end stops all clocks. Spectator estimates cannot tell us what was noticed.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = read()
    m = z["dt"] == 16
    ix = np.flatnonzero(m)
    frame = development()[0].iloc[z["r"][m]]
    slots = local(z)[m]
    _, resp, lag, reply = labels(z)
    actual = resp[m, :, :, :5]
    ready = support(z, m)["ready"]
    odds = baseline(z, m, "strict")[1]
    q = models(FILE, z, m, "strict")["cover"]
    trio = q[:, :, 36:].reshape(-1, 10, 5, 6)[..., :5]
    death = q[:, :, 10:20].sum(2)
    anygun = trio.sum((2, 3))
    with np.load(KIT) as f:
        held = f["names"][f["code"][m]]
    groups = []
    results = []
    for kind, cut in [("Reply", 0.105), ("Exact", 0.07), ("Covered", 0.045), ("Elsewhere", 0.06)]:
        p = trio * (ready if kind == "Covered" else ~ready if kind == "Elsewhere" else 1.0)
        best = p.reshape(len(ix), 10, 25).argmax(2)
        mx = p.max((2, 3))
        score = anygun if kind == "Reply" else mx
        top = score.max(1)
        which = score.argmax(1)
        sel = np.flatnonzero(top >= cut)
        calls = sel[np.unique(z["r"][ix[sel]], return_index=True)[1]]
        rows = []
        leads = []
        starts = []
        hits = 0
        for i in calls[np.argsort(-top[calls])]:
            a = ix[i]
            rec = frame.iloc[i]
            killer = z["killer"][a]
            src = which[i]
            header = name(slots[i, src])

            def pair(r, i=i, best=best):
                j, k = divmod(int(best[i, r]), 5)
                return j, k, name(slots[i, OPP[r, j]]), name(slots[i, r // 5 * 5 + k])

            j, k, target, ally = pair(src)
            pick = "is traded by a teammate" if kind == "Reply" else f"falls to {target}, answered by {ally}"
            ok = (actual[i, src].sum() if kind == "Reply" else actual[i, src, j, k]) > 0.5
            if ok:
                hits += 1
                jj = np.where(actual[i, src] > 0)[0].item()
                leads.append(reply[a, src, jj] / 64)
                starts.append(lag[a, src, jj] / 64)
            friends = []
            story = []
            for r, slot in enumerate(slots[i]):
                x = z["state"][a, slot]
                if x[5] <= 0:
                    continue
                flags = [f"{int(x[5])} HP", held[i, 1, slot] or "No item reported"]
                if slot == killer:
                    flags.append("Initial killer")
                if mx[i, r] > 1e-9:
                    f, g, opp, mate = pair(r)
                    flags.extend(
                        ["vs " + opp, "reply by " + mate, "Line now" if ready[i, r, f, g] else "No ready line"]
                    )
                hint = "No gun death in window"
                if lag[a, r].min() < 999:
                    u = lag[a, r].argmin()
                    hint = f"Fell to {name(slots[i, OPP[r, u]])} +{lag[a, r, u] / 64:.3f} s"
                    if actual[i, r].sum() > 0.5:
                        v = actual[i, r, u].argmax()
                        hint += f" · {name(slots[i, 5 * (r // 5) + v])} answered +{reply[a, r, u] / 64:.3f} s"
                    else:
                        hint += " · No gun trade"
                if r == src:
                    story.append(name(slot) + " · " + hint)
                friends.append(
                    [
                        name(slot),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        hint,
                        death[i, r],
                        anygun[i, r],
                        mx[i, r],
                    ]
                )
            story.append(("T" if z["win"][a] == (killer < 5) else "CT") + " won")
            team = f"{name(killer)} killed {name(z['victim'][a])} {z['age'][a] / 64:.2f} s ago"
            side = "T" if killer < 5 else "CT"
            rate = f"{side} win estimate {odds[i]:.0%}"
            lines = f"death in {(96 - z['age'][a]) / 64:.2f} s · reply in another 1.50 s"
            rows.append(
                dict(
                    meta=f"{rec.pair} · {rec['map']} · R{rec['round']} · Tick {z['tick'][a]}",
                    a=header,
                    b=target,
                    pick=pick,
                    p=top[i],
                    lines=lines,
                    friends=friends,
                    team=team,
                    odds=rate,
                    result=" · ".join(story),
                    ok=bool(ok),
                )
            )
        n = len(rows)
        assert 0 < hits < n
        avg = top[calls].mean()
        groups.append(
            dict(name=f"{kind} · ≥{cut:.0%}", rows=rows, hits=hits, avg=avg, metric=6 if kind == "Reply" else 7)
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
                death_lead=np.median(starts),
                expected=avg,
                rate=hits / n,
                lead_seconds=np.median(leads),
                early=(np.array(leads) >= 0.25).sum(),
            )
        )
    path = CACHE / "dueldesk_local" / "kosmochlor.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "kosmochlordeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
