"""Smithsonite. Hidden sight lines, spectator replay only.

Review the first qualifying threshold crossing in each development
round. No forecast is filtered by later availability. For a pair call
the shooter and target must both be correct. Same-target simultaneous
attackers count as a miss on a pair call. The number of such calls is
also reported. For a target call only the recipient must be correct.
"""

import json

import numpy as np
import pandas as pd
from anglesitedeck16 import name
from anglesitedeck16 import page as template
from smithsonitescore16 import FILE, OUT, REV, A, B, development, roles, sample, screen


def page():
    s = template().replace("Anglesite", "Smithsonite").replace("Who gets the bomb next?", "Who makes first contact?")
    s = s.replace("Pick a player before the plant", "The sampled lines were blocked. Pick the first damaging pair")
    s = s.replace("First pickup by 20 s", "Deals first damage").replace("Plant by 20 s", "Takes first damage")
    s = s.replace("Pick up first and plant", "First gun death").replace(" Dashes indicate CT slots.", "")
    return (
        s[: s.index("<p>At wound")]
        + """<p>Read each preplant round two seconds after a wound.
There was no clear enemy ray at that instant or a quarter second earlier.
The model projects static sight lines from current motion, keeping smoke and posture fixed.
Forecast the first opposing gun damage in the next two seconds or name just the
recipient. Simultaneous sources count as a miss for pair calls. Different recipients
on the same tick count as a miss for both. Keep the first call of each type per round.
The round estimate uses projected death probabilities blended with the earlier model.
These are spectator estimates, including information the players may lack.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = sample()
    frame = development()[0].iloc[z["r"]]
    h = screen(z)
    groups = []
    results = []
    with np.load(FILE) as f:
        for a in ("r", "tick"):
            np.testing.assert_array_equal(f[a], z[a])
        path = f["path"]
        p = path[:, :, 0]
        win = f["win"]
        kill = roles(path[:, :, 1:3].sum(2))
    give = roles(p, True)
    receive = roles(p)
    n = len(h)
    row = np.arange(n)
    for kind, cut in [("Pair", 0.20), ("Pair", 0.40), ("Target", 0.35), ("Target", 0.55)]:
        pair = kind == "Pair"
        if pair:
            e = p.argmax(1)
            top = p.max(1)
            target = B[e]
            hit = z["edge"][row, e] == 1
        else:
            target = receive.argmax(1)
            e = np.where(target[:, None] == B, p, -1).argmax(1)
            top = receive.max(1)
            hit = z["hit"][row, target]
        sel = np.flatnonzero(h & (top >= cut))
        calls = sel[np.unique(z["r"][sel], return_index=True)[1]]
        rows = []
        for i in calls[np.argsort(-top[calls])]:
            rec = frame.iloc[i]
            friends = []
            source = A[e[i]]
            dst = target[i]
            for j in np.flatnonzero(z["live"][i]):
                x = z["x"][i, 0, j]
                flags = [f"{int(x[5])} HP"]
                if z["kit"][i, j, 0]:
                    flags.append("C4")
                if z["activity"][i, j, 0] < 32:
                    flags.append("Fired")
                if x[14] > 0:
                    flags.append("Flash timer")
                hints = []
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
                        give[i, j],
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
            u = e[i]
            line = "Open with both projected" if z["front"][i, u] else "No projected line"
            if z["shooter"][i, u]:
                line = "Shooter motion alone opens a line"
            if z["victim"][i, u]:
                line = "Target motion alone opens a line"
            text = f"{name(source)} → {name(dst)} {p[i, u]:.1%} · Reverse {p[i, REV[u]]:.1%}"
            rows.append(
                dict(
                    meta=f"{rec.pair} · {rec['map']} · R{rec['round']} · Tick {z['tick'][i]}",
                    a=name(source if pair else dst),
                    b=name(dst) if pair else "",
                    pick="Hits " + name(dst) if pair else "Takes first damage",
                    p=top[i],
                    lines="within 2 seconds",
                    friends=friends,
                    team=text,
                    odds=f"Half-second projection · {line} · T win {win[i]:.1%}",
                    result=" · ".join(story),
                    ok=bool(hit[i]),
                )
            )
        hits = hit[calls]
        lead = z["lead"][calls][hits] / 64
        assert 0 < hits.sum() < len(calls)
        avg = top[calls].mean()
        groups.append(
            dict(name=f"{kind} ≥{cut:.0%}", rows=rows, hits=int(hits.sum()), avg=avg, metric=5 if pair else 6)
        )
        for ok in [True, False]:
            q = next(v for v in rows if v["ok"] == ok)
            print(q["meta"], q["team"], q["odds"], q["result"])
        results.append(
            dict(
                kind=kind,
                cut=cut,
                n=len(calls),
                rounds=len(np.unique(z["r"][h])),
                hits=hits.sum(),
                miss=len(calls) - hits.sum(),
                expected=avg,
                rate=hits.mean(),
                median=np.median(lead),
                one=(lead >= 1).sum(),
                tied_source=(np.count_nonzero(z["edge"][calls], axis=1) > 1).sum(),
            )
        )
    path = OUT / "dueldesk_local" / "smithsonite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "smithsonitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
