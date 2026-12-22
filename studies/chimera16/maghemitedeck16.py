"""Maghemite. Replay the first quiet gun damage by source and recipient.

Use the Direct arm on every eligible +250 ms reading. A correct
call needs both names. Retain the first call per round per list.
Multiple simultaneous first hits credit any matching pair on the
card, while model comparisons split ties. Offline spectators only.
"""

import json

import numpy as np
import pandas as pd
from maghemitefocus16 import FILE, OUT, development, gather, read, target, terms
from ramsdellitedeck16 import CACHE, SAVE, name
from ramsdellitedeck16 import page as template


def page():
    s = template().replace("Ramsdellite", "Maghemite").replace("Who fires next?", "Who hits whom next?")
    s = s.replace("Track the rivals who went quiet", "Review the next exchange")
    s = (
        s.replace("Fires first", "First damage given")
        .replace("Hits killer first", "First damage taken")
        .replace("Trades killer", "Trade by any rival")
    )
    s = s.replace("Gold marks the forecast player.", "Gold marks the predicted pair. Dashes mean ineligible.")
    return (
        s[: s.index("<p>Start 250")]
        + """<p>Pause 250 ms after the initial reading of a gun kill. Which rival with no gunfire
in the last 750 ms deals the first gun damage among that group, and who takes it?
Score both names through 1.5 seconds from the original kill. Another target counts as a miss.
The alternate list calls damage to someone other than the original killer. All quiet rivals and all their opponents
compete in the same forecast. Other gunfire does not end the race. A tie counts if it includes the named pair.
The trade metric covers every living rival, including those already firing. Spectator information only.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = read()
    frame = development()[0].iloc[z["r"]]
    quiet, lag, y = target(z)
    pred = terms(z, gather(FILE, z, "strict")["direct"])
    price = gather(SAVE, z, "strict")["stage"]
    prob = pred["edge"][:, :25]
    valid = (z["dt"] == 16) & quiet.any(1)
    groups = []
    results = []
    for alternate, cut in [(False, 0.25), (False, 0.5), (True, 0.15), (True, 0.35)]:
        kind = "Alternate" if alternate else "All"
        scores = prob.copy()
        if alternate:
            scores[np.arange(25)[None] % 5 == z["killer"][:, None] % 5] = 0
        top = scores.max(1)
        which = scores.argmax(1)
        sel = np.flatnonzero(valid & (top >= cut))
        calls = sel[np.unique(z["r"][sel], return_index=True)[1]]
        rows = []
        leads = []
        hits = ties = 0
        for i in calls[np.argsort(-top[calls])]:
            rec = frame.iloc[i]
            killer = z["killer"][i]
            offset = 5 if killer < 5 else 0
            src = offset + which[i] // 5
            dst = 5 - offset + which[i] % 5
            first = lag[i].min()
            actual = (lag[i] == first) & (first < 999)
            hit = actual[src % 5, dst % 5]
            if hit:
                hits += 1
                leads.append(first / 64)
                ties += int(actual.sum() > 1)
            friends = []
            for j in np.flatnonzero(z["state"][i, :, 5] > 0):
                x = z["state"][i, j]
                r = j % 5
                rival = j // 5 != killer // 5
                eligible = rival and quiet[i, r]
                role = ("Quiet" if eligible else "Recent fire") if rival else ("Killer" if j == killer else "Ally")
                flags = [role, f"{int(x[5])} HP"]
                if x[14] > 0:
                    flags.append("Flash timer")
                hint = "First hit" if (actual[r].any() if rival else actual[:, r].any()) else "Outside first hit"
                if rival and z["trader"][i] == r:
                    hint += " · Traded"
                friends.append(
                    [
                        name(j),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        hint,
                        pred["source"][i, r] if eligible else -1,
                        pred["victim"][i, r] if not rival else -1,
                        pred["actor"][i, r] if rival else -1,
                    ]
                )
            story = [
                f"{name(offset + a)} hit {name(5 - offset + b)} at +{first / 64:.3f} s"
                for a, b in zip(*np.where(actual), strict=True)
            ] or ["No qualifying hit"]
            if z["trader"][i] != 5:
                story.append(f"{name(offset + z['trader'][i])} traded at +{z['trade'][i] / 64:.3f} s")
            else:
                story.append("No trade")
            story.append(("T" if z["win"][i] == (killer < 5) else "CT") + " won")
            team = f"{name(killer)} killed {name(z['victim'][i])} {z['age'][i] / 64:.2f} s ago"
            side = "T" if killer < 5 else "CT"
            odds = f"{side} round odds · {price[i]:.1%} · Any quiet hit {pred['any'][i]:.1%}"
            rows.append(
                dict(
                    meta=f"{rec.pair} · {rec['map']} · R{rec['round']} · Tick {z['tick'][i]}",
                    a=name(src),
                    b=name(dst),
                    pick="Hits " + name(dst),
                    p=top[i],
                    lines=f"within {(96 - z['age'][i]) / 64:.2f} s",
                    friends=friends,
                    team=team,
                    odds=odds,
                    result=" · ".join(story),
                    ok=bool(hit),
                )
            )
        n = len(rows)
        assert 0 < hits < n
        avg = top[calls].mean()
        groups.append(dict(name=f"{kind} · ≥{cut:.0%}", rows=rows, hits=hits, avg=avg, metric=5))
        for ok in [True, False]:
            v = next(vv for vv in rows if vv["ok"] == ok)
            print(kind, v["meta"], v["a"], v["b"], round(v["p"], 3), v["team"], v["result"])
        results.append(
            dict(
                task=kind,
                cut=cut,
                n=n,
                rounds=len(np.unique(z["r"][valid])),
                hits=hits,
                miss=n - hits,
                ties=ties,
                expected=avg,
                rate=hits / n,
                lead_seconds=np.median(leads),
                early=(np.array(leads) >= 0.25).sum(),
            )
        )
    path = CACHE / "dueldesk_local" / "maghemite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "maghemitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
