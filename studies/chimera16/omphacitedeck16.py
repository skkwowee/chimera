"""Omphacite. Spectator review of stopping, firing and damage.

First call per list per round. The two participants are selected
at the pause. Round estimate uses the original Augite forecast.
"""

import json

import numpy as np
import pandas as pd
from akaganeitedeck16 import CACHE, local, name
from akaganeitedeck16 import page as template
from hedenbergiteprice16 import baseline
from omphacitepath16 import FILE, OUT, development, models, read, sample, terms
from riebeckiteready16 import KIT


def page():
    s = template().replace("Akaganeite", "Omphacite").replace("Who takes damage?", "Will they slow down and hit?")
    s = s.replace("Check each player after a kill", "Check movement before damage")
    s = s.replace("Takes gun damage", "Slow on an open line").replace("Dies to gunfire", "Slow then damage")
    s = s.replace("Wounded without gun death", "Fire, slow and damage")
    return (
        s[: s.index("<p>Start 250")]
        + """<p>Each row shows the target first. Check the named opponent after 250 ms.
Slow requires an estimated open line inside 45 degrees and movement of at most 7.2 units
in the preceding 125 ms. Damage requires that opponent to hit the target after this sample
by the original kill plus 1.5 seconds or round end. Fire adds any shot in the first 250 ms.
Braking starts with an open line and a moving opponent. Emerging starts with a closed line
projected to open. Spectator estimates cannot establish intent or perception.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = read()
    m, y, mask, t, _, code = sample(z)
    ix = np.flatnonzero(m)
    frame = development()[0].iloc[z["r"][m]]
    slots = local(z)[m]
    keep = z["dt"] == 16
    pred = terms(models(FILE, z, keep, "strict")["sequence"])
    actual = terms(y)
    odds = baseline(z, keep, "strict")[1][m[keep]]
    with np.load(KIT) as f:
        held = f["names"][f["code"][m]]
    groups = []
    results = []
    for kind, cut, key, tag in [
        ("Braking", 0.35, "slow", "fast"),
        ("Conversion", 0.20, "setup", "fast"),
        ("Follow", 0.25, "follow", "open"),
        ("Emerging", 0.1, "setup", "emerge"),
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
                "slow": "faces a slowed opponent with a line · ",
                "setup": "takes damage after a slow open sample from ",
                "follow": "takes damage after early fire and a slow open sample from ",
            }[key] + target
            ok = actual[key][i, src, j] > 0.5
            if ok:
                hits += 1
                lead = 16 if key == "slow" else t[i, src, j]
                assert 16 <= lead < 999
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
                flags = [f"{int(x[5])} HP", gun, "vs " + other, "Open now" if mask["open"][i, r, u] else "Closed now"]
                if slot == killer:
                    flags.append("Initial killer")
                if mask["multiple"][i, r].any():
                    flags.append("Multiple threats")
                c = code[i, r, u]
                hint = (
                    other
                    + (" fired" if c >= 4 else " did not fire")
                    + " · "
                    + ["Closed", "Moving with line", "Slow with line", "Pair interrupted"][c % 4]
                    + " at 250 ms"
                )
                hint += (
                    f" · Damage +{t[i, r, u] / 64:.3f} s"
                    if t[i, r, u] < 999
                    else " · No later damage from this opponent"
                )
                if r == src:
                    story.append(name(slot) + " · " + hint)
                friends.append(
                    [
                        name(slot),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        hint,
                        pred["slow"][i, r, u],
                        pred["setup"][i, r, u],
                        pred["follow"][i, r, u],
                    ]
                )
            story.append(("T" if z["win"][a] == (killer < 5) else "CT") + " won")
            team = f"{name(killer)} killed {name(z['victim'][a])} {z['age'][a] / 64:.2f} s ago"
            side = "T" if killer < 5 else "CT"
            rate = f"{side} win estimate {odds[i]:.0%}"
            lines = "at 250 ms" if key == "slow" else f"within {(96 - z['age'][a]) / 64:.2f} s"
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
                metric={"slow": 5, "setup": 6, "follow": 7}[key],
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
    path = CACHE / "dueldesk_local" / "omphacite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "omphacitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
