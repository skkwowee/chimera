"""Jadeite. Spectator review of the next three sight samples.

First call per list per round. The two participants are selected
at the pause. Round estimate uses the original Augite forecast.
"""

import json

import numpy as np
import pandas as pd
from akaganeitedeck16 import CACHE, local, name
from akaganeitedeck16 import page as template
from hedenbergiteprice16 import baseline
from jadeitepath16 import FILE, OUT, development, models, read, sample, terms
from riebeckiteready16 import KIT


def page():
    s = template().replace("Akaganeite", "Jadeite").replace("Who takes damage?", "Will the angle stay open?")
    s = s.replace("Check each player after a kill", "Check the next three sight samples")
    s = s.replace("Takes gun damage", "Any open sample").replace("Dies to gunfire", "Three open samples")
    s = s.replace("Wounded without gun death", "Open sample and damage")
    return (
        s[: s.index("<p>Start 250")]
        + """<p>Each row names a player and the opponent most likely to meet the selected condition
against that player. Opening starts with no estimated line. Hold starts with a line.
Check at 125, 250 and 375 ms. Require an unflashed ray within 45 degrees.
Joint also requires that opponent to deal gun damage before the original kill plus 1.5 seconds
or round end. The hit may come before the sampled opening. Multiple requires a player facing
at least two ready threats now. Estimates use spectator data and cannot tell us what was noticed.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = read()
    m, y, mask, t, _, sight = sample(z)
    ix = np.flatnonzero(m)
    frame = development()[0].iloc[z["r"][m]]
    slots = local(z)[m]
    keep = z["dt"] == 16
    pred = terms(models(FILE, z, keep, "strict")["chain"])
    actual = terms(y)
    odds = baseline(z, keep, "strict")[1][m[keep]]
    with np.load(KIT) as f:
        held = f["names"][f["code"][m]]
    groups = []
    results = []
    for kind, cut, key, tag in [
        ("Opening", 0.5, "any", "closed"),
        ("Hold", 0.5, "allthree", "open"),
        ("Joint", 0.3, "both", "closed"),
        ("Multiple", 0.4, "both", "multiple"),
    ]:
        prob = pred[key] * mask[tag]
        v = prob.max(2)
        pick_j = np.where(mask[tag].any(2), prob.argmax(2), pred[key].argmax(2))
        top = v.max(1)
        which = v.argmax(1)
        sel = np.flatnonzero(top >= cut)
        calls = sel[np.unique(z["r"][ix[sel]], return_index=True)[1]]
        rows = []
        leads = []
        hits = ties = 0
        for i in calls[np.argsort(-top[calls])]:
            a = ix[i]
            rec = frame.iloc[i]
            killer = z["killer"][a]
            src = which[i]
            j = pick_j[i, src]
            header = name(slots[i, src])
            target = name(slots[i, j + 5 * (src < 5)])
            pick = {
                "any": "comes into view of ",
                "allthree": "stays in view of ",
                "both": "appears and takes damage from ",
            }[key] + target
            ok = actual[key][i, src, j] > 0.5
            if ok:
                hits += 1
                lead = (
                    t[i, src, j]
                    if key == "both"
                    else (24 if key == "allthree" else 8 * (1 + sight[i, src, j, 1:].argmax()))
                )
                leads.append(lead / 64)
            friends = []
            story = []
            for r, slot in enumerate(slots[i]):
                x = z["state"][a, slot]
                if x[5] <= 0:
                    continue
                u = pick_j[i, r]
                other = name(slots[i, u + 5 * (r < 5)])
                gun = held[i, 1, slot] or "No item reported"
                flags = [f"{int(x[5])} HP", gun, "vs " + other, "Open now" if sight[i, r, u, 0] else "Closed now"]
                if slot == killer:
                    flags.append("Initial killer")
                if mask["multiple"][i, r].any():
                    flags.append("Multiple threats")
                visible = ", ".join(str(125 * k) for k in range(1, 4) if sight[i, r, u, k])
                hint = f"{other} line at +{visible} ms" if visible else "No open sample for " + other
                hint += f" · Damage +{t[i, r, u] / 64:.3f} s" if t[i, r, u] < 999 else " · No damage from this opponent"
                if r == src:
                    story.append(name(slot) + " · " + hint)
                friends.append(
                    [
                        name(slot),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        hint,
                        pred["any"][i, r, u],
                        pred["allthree"][i, r, u],
                        pred["both"][i, r, u],
                    ]
                )
            story.append(("T" if z["win"][a] == (killer < 5) else "CT") + " won")
            team = f"{name(killer)} killed {name(z['victim'][a])} {z['age'][a] / 64:.2f} s ago"
            side = "T" if killer < 5 else "CT"
            rate = f"{side} win estimate {odds[i]:.0%}"
            lines = "over 375 ms" if key != "both" else f"within {(96 - z['age'][a]) / 64:.2f} s"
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
            dict(
                name=f"{kind} · ≥{cut:.0%}",
                rows=rows,
                hits=hits,
                avg=avg,
                metric={"any": 5, "allthree": 6, "both": 7}[key],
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
    path = CACHE / "dueldesk_local" / "jadeite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "jadeitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
