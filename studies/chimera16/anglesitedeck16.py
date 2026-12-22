"""Anglesite. Review first predicted pickup or plant by a named T.

Development only. Keep spectator information separate from player tips.
Each list selects the first threshold crossing in each round.
"""

import json

import numpy as np
import pandas as pd
from anglesitebank16 import load
from anglesitescore16 import FILE, OUT, development
from orpimentdeck16 import page as template
from rhodonitedeck16 import name


def page():
    s = template().replace("Orpiment", "Anglesite").replace("Will T plant in 20 seconds?", "Who gets the bomb next?")
    s = (
        s.replace("Site A proximity", "First pickup by 20 s")
        .replace("Site B proximity", "Plant by 20 s")
        .replace("Survival of each duelist", "Pick up first and plant")
    )
    s = s.replace(
        "Route distances are in map units. C4 marks the carrier at impact.",
        "C4 marks the current holder. Dashes indicate CT slots.",
    )
    s = s.replace("el('metric').value=5", "el('metric').value=data[+el('mode').value].metric")
    return (
        s[: s.index("<p>At 250")]
        + """<p>At wound +250 ms, call the next player to pick up C4 before any plant, or the player
who plants. Each list takes the first qualifying call per round. The event must occur in
20 seconds. A different actor or no event counts as a miss. Pickup and plant use the
direct model. The combined action uses the sequence model. An unresolved drop refers to
the release report and may differ from where the bomb landed. All positions are
spectator information.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = load()
    frame = development()[0].iloc[z["r"]]
    groups = []
    results = []
    with np.load(FILE) as f:
        for a in ("r", "tick"):
            np.testing.assert_array_equal(f[a], z[a])
        p = f["direct"]
        both = f["p"][:, 15:20]
        win = f["win"]
    at, who, drop, source, when, dst = z["future"].T[:6]
    for kind, start, cut in [("Pickup", 0, 0.40), ("Pickup", 0, 0.65), ("Plant", 5, 0.50), ("Plant", 5, 0.75)]:
        mass = p[:, start : start + 5]
        top = mass.max(1)
        actor = mass.argmax(1)
        sel = np.flatnonzero(top >= cut)
        calls = sel[np.unique(z["r"][sel], return_index=True)[1]]
        t, k = (when, dst) if start == 0 else (at, who)
        hit = (t <= 1280) & (k == actor)
        rows = []
        for i in calls[np.argsort(-top[calls])]:
            rec = frame.iloc[i]
            a, b = z["i"][i], z["j"][i]
            friends = []
            for j in np.flatnonzero(z["live"][i]):
                x = z["cur"][i, j]
                flags = [f"{int(x[5])} HP"]
                if z["item"][i, j, 0]:
                    flags.append("C4")
                if j == a:
                    flags.append("Shooter")
                if j == b:
                    flags.append("Wounded")
                if z["shots"][i, j]:
                    flags.append("Fired")
                if x[14] > 0:
                    flags.append("Flash timer")
                hints = []
                for lag, pos, label in [(drop, source, "Dropped"), (when, dst, "Recovered"), (at, who, "Planted")]:
                    if lag[i] <= 1280 and pos[i] == j:
                        hints.append(f"{label} +{lag[i] / 64:.2f} s")
                scores = [p[i, j], p[i, 5 + j], both[i, j]] if j < 5 else [-1] * 3
                friends.append(
                    [
                        name(j),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        " · ".join(hints) or "No listed C4 event",
                        *scores,
                    ]
                )
            result = (
                f"{kind} by {name(k[i])} at +{t[i] / 64:.2f} s" if t[i] <= 1280 else "No " + kind.lower() + " in 20 s"
            )
            result += " · " + ("T" if z["win"][i] else "CT") + " won"
            carrier = (
                "C4 held"
                if z["item"][i, :, 0].any()
                else ("Unresolved drop" if z["release"][i, 0] else "Holder unknown")
            )
            rows.append(
                dict(
                    meta=f"{rec.pair} · {rec['map']} · R{rec['round']} · Tick {z['tick'][i]}",
                    a=name(actor[i]),
                    b="",
                    pick=kind,
                    p=top[i],
                    lines="within 20 s",
                    friends=friends,
                    team=f"{carrier} · Any pickup {p[i, :5].sum():.1%} · Plant {p[i, 5:10].sum():.1%}",
                    odds=f"T win {win[i]:.1%}",
                    result=result,
                    ok=bool(hit[i]),
                )
            )
        hits = hit[calls]
        lead = t[calls][hits] / 64
        assert 0 < hits.sum() < len(calls)
        avg = top[calls].mean()
        groups.append(dict(name=f"{kind} ≥{cut:.0%}", rows=rows, hits=int(hits.sum()), avg=avg, metric=5 + start // 5))
        print(rows[0]["meta"], rows[0]["result"], next(v["meta"] for v in rows if not v["ok"]))
        results.append(
            dict(
                kind=kind,
                cut=cut,
                n=len(calls),
                rounds=len(np.unique(z["r"])),
                hits=hits.sum(),
                miss=(~hits).sum(),
                other=((t[calls] <= 1280) & ~hits).sum(),
                expected=avg,
                rate=hits.mean(),
                median=np.median(lead),
                five=(lead >= 5).sum(),
            )
        )
    path = OUT / "dueldesk_local" / "anglesite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "anglesitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
