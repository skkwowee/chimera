"""Ferberite. Spectator cards for both sides' next gun kill.

Every call names two players. The safe list additionally requires
the new killer to survive 96 more ticks. Other excludes pairs with
the original killer without excluding competing events. A tie credits
any of the actual first pairs. Development only, no live advice.
"""

import json

import numpy as np
import pandas as pd
from ferberitelife16 import CACHE, DST, FILE, OUT, SRC, development, local, next_life, read, times
from ferberitesurvive16 import SAVE, gather, unpack
from maghemitedeck16 import name
from maghemitedeck16 import page as template


def page():
    s = template().replace("Maghemite", "Ferberite").replace("Who hits whom next?", "Who gets the next kill?")
    s = s.replace("Review the next exchange", "Review both sides of a fight")
    s = (
        s.replace("First damage given", "Next gun kill")
        .replace("First damage taken", "Next gun death")
        .replace("Trade by any rival", "Kills and survives")
    )
    s = s.replace(" Dashes mean ineligible.", "")
    return (
        s[: s.index("<p>Pause 250")]
        + """<p>Review the first opposing gun kill after this reading. Stop 1.5 seconds
after the initial kill or at round end. Both names must match. Other restricts predictions to pairs without
the initial killer. A different first kill is a miss.
Safe requires the new killer to survive another 1.5 seconds or
reach round end alive. A simultaneous first kill counts if the pair matches. Keep one call per list per round.
The two round estimates compare resources and state with a forecast including the next kill and survival.
All cards use spectator information. Movement and cue estimates do not show awareness.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = read()
    frame = development()[0].iloc[z["r"]]
    lag = times(z)
    slots = local(z)
    y = next_life(z, lag)
    q = gather(FILE, z, "strict")["stage"]
    pred = unpack(z, q)
    price = gather(SAVE, z, "strict")
    active = z["dt"] == 16
    groups = []
    results = []
    for kind, cut in [("All", 0.25), ("All", 0.50), ("Other", 0.25), ("Safe", 0.35)]:
        scores = q[:, :100:2].copy() if kind == "Safe" else pred["pair"][:, :50].copy()
        if kind == "Other":
            scores[((z["killer"] % 5)[:, None] + 5 == SRC) | ((z["killer"] % 5)[:, None] + 5 == DST)] = 0
        top = scores.max(1)
        which = scores.argmax(1)
        sel = np.flatnonzero(active & (top >= cut))
        calls = sel[np.unique(z["r"][sel], return_index=True)[1]]
        rows = []
        leads = []
        hits = ties = 0
        for i in calls[np.argsort(-top[calls])]:
            rec = frame.iloc[i]
            killer = z["killer"][i]
            src = slots[i, SRC[which[i]]]
            dst = slots[i, DST[which[i]]]
            first = lag[i, 1].min()
            actual = np.flatnonzero((lag[i, 1] == first) & (first < 999))
            hit = (which[i] in actual) and (kind != "Safe" or y[i, 2 * which[i]] > 0)
            if hit:
                hits += 1
                leads.append(first / 64)
                ties += int(len(actual) > 1)
            friends = []
            for j in np.flatnonzero(z["state"][i, :, 5] > 0):
                x = z["state"][i, j]
                r = np.flatnonzero(slots[i] == j).item()
                role = "Initial killer" if j == killer else ("Ally" if j // 5 == killer // 5 else "Opponent")
                flags = [role, f"{int(x[5])} HP"]
                if x[14] > 0:
                    flags.append("Flash timer")
                hint = "Neither"
                if r in SRC[actual]:
                    hint = "Next killer"
                if r in DST[actual]:
                    hint = "Next victim"
                friends.append(
                    [
                        name(j),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        hint,
                        pred["actor"][i, r],
                        pred["victim"][i, r],
                        pred["safe_actor"][i, r],
                    ]
                )
            story = []
            for a in actual:
                fate = "survived" if y[i, 2 * a] > 0 else "also fell"
                story.append(
                    f"{name(slots[i, SRC[a]])} killed {name(slots[i, DST[a]])} at +{first / 64:.3f} s and {fate}"
                )
            if not story:
                story.append("No opposing gun kill in the window")
            story.append(("T" if z["win"][i] == (killer < 5) else "CT") + " won")
            team = f"{name(killer)} killed {name(z['victim'][i])} {z['age'][i] / 64:.2f} s ago"
            side = "T" if killer < 5 else "CT"
            odds = f"{side} odds · State {price['state'][i]:.1%} · With fight {price['stage'][i]:.1%}"
            pick = "Kills " + name(dst) + (" and survives" if kind == "Safe" else "")
            rows.append(
                dict(
                    meta=f"{rec.pair} · {rec['map']} · R{rec['round']} · Tick {z['tick'][i]}",
                    a=name(src),
                    b=name(dst),
                    pick=pick,
                    p=top[i],
                    lines=f"kill within {(96 - z['age'][i]) / 64:.2f} s",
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
        groups.append(
            dict(name=f"{kind} · ≥{cut:.0%}", rows=rows, hits=hits, avg=avg, metric=7 if kind == "Safe" else 5)
        )
        for ok in [True, False]:
            v = next(vv for vv in rows if vv["ok"] == ok)
            print(kind, v["meta"], v["a"], v["b"], round(v["p"], 3), v["team"], v["odds"], v["result"])
        results.append(
            dict(
                task=kind,
                cut=cut,
                n=n,
                rounds=len(np.unique(z["r"][active])),
                hits=hits,
                miss=n - hits,
                ties=ties,
                expected=avg,
                rate=hits / n,
                lead_seconds=np.median(leads),
                early=(np.array(leads) >= 0.25).sum(),
            )
        )
    path = CACHE / "dueldesk_local" / "ferberite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "ferberitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
