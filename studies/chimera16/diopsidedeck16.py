"""Diopside. Does help arrive in time?

Offline development only. Include any tied first teammate.
First call per list per round. No intent or causal claims.
"""

import json

import numpy as np
import pandas as pd
from akaganeitedeck16 import CACHE, local, name
from akaganeitedeck16 import page as template
from diopsideblend16 import OUT, development, forecasts, problem, read, stats
from diopsidelink16 import observe
from riebeckiteready16 import KIT


def page():
    s = template().replace("Akaganeite", "Diopside").replace("Who takes damage?", "When does help arrive?")
    s = s.replace("Check each player after a kill", "Follow one teammate through the exchange")
    s = s.replace("Takes gun damage", "Teammate hits threat").replace("Dies to gunfire", "Hit and player alive")
    s = s.replace("Wounded without gun death", "Hit at or after death")
    return (
        s[: s.index("<p>Start 250")]
        + """<p>Choose one threat per player by current weapon readiness,
aim and sight probes. Name the first other teammate to damage that threat by gunfire.
The player may also hit the threat. Alive requires the player to survive through the deadline,
1.5 seconds after the original kill or round end. Exposed adds an estimated clear line and a ready,
unflashed threat facing within 45 degrees. Late requires the player to die at or before help.
Tied helpers count. Bars include all possible teammates. The round odds condition only on whether
any teammate hits that threat. These are spectator estimates. They cannot show that a teammate
intended to rescue the player or that a hit changed the result.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = read()
    m = z["dt"] == 16
    ix = np.flatnonzero(m)
    frame = development()[0].iloc[z["r"][m]]
    slots = local(z)[m]
    j, y, time, death, h, _, masks = problem(z, m)
    q = forecasts(z, m, "strict", j, masks)[0]["flat"]
    pred = stats(q)
    late = q[:, :, :15].reshape(len(ix), 10, 5, 3)[..., 2]
    truth = y[:, :, :15].reshape(len(ix), 10, 5, 3)
    odds, _, yes, no, _ = observe(z, m, "strict", j, masks)
    with np.load(KIT) as f:
        held = f["names"][f["code"][m]]
    groups = []
    results = []
    for kind, cut in [("Helper", 0.6), ("Alive", 0.55), ("Exposed", 0.25), ("Late", 0.09)]:
        v = late if kind == "Late" else pred["assist" if kind == "Helper" else "named"]
        if kind == "Exposed":
            v = v * masks["edge"][..., None]
        scores = v.reshape(len(ix), -1)
        which = scores.argmax(1)
        top = scores.max(1)
        sel = np.flatnonzero(top >= cut)
        calls = sel[np.unique(z["r"][ix[sel]], return_index=True)[1]]
        rows = []
        leads = []
        hits = ties = 0
        for i in calls[np.argsort(-top[calls])]:
            a = ix[i]
            rec = frame.iloc[i]
            killer = z["killer"][a]
            src, k = divmod(which[i], 5)
            helper = k + 5 * (src >= 5)
            dst = j[i, src]
            header = name(slots[i, src])
            target = name(slots[i, dst])
            hit = (truth[i, src, k].sum() if kind == "Helper" else truth[i, src, k, 2 if kind == "Late" else 0]) > 0
            pick = name(slots[i, helper]) + " hits " + target
            if kind == "Late":
                pick += " at or after " + header + " falls"
            elif kind != "Helper":
                pick += " and " + header + " survives"
            if hit:
                hits += 1
                leads.append(time[i, src] / 64)
                ties += int((h[i, src] == time[i, src]).sum() > 1)
            friends = []
            story = []
            for r, abs_slot in enumerate(slots[i]):
                x = z["state"][a, abs_slot]
                if x[5] <= 0:
                    continue
                gun = held[i, 1, abs_slot] or "No item reported"
                flags = [f"{int(x[5])} HP", gun]
                if held[i, 0, abs_slot] != held[i, 1, abs_slot]:
                    flags.append("Item changed")
                if x[9] > 0:
                    flags.append("Reload")
                if abs_slot == killer:
                    flags.append("Initial killer")
                if x[14] > 0:
                    flags.append("Flash timer")
                flags.append("vs " + name(slots[i, j[i, r]]))
                if masks["gap"][i, r]:
                    flags.append("Weapon gap")
                hint = "Alive at deadline" if death[i, r] == 999 else f"Fell +{death[i, r] / 64:.3f} s"
                if time[i, r] < 999:
                    helpers = " + ".join(
                        name(slots[i, u + 5 * (r >= 5)]) for u in np.flatnonzero(h[i, r] == time[i, r])
                    )
                    hint += f" · {helpers} hit {name(slots[i, j[i, r]])} +{time[i, r] / 64:.3f} s"
                else:
                    hint += " · No teammate hit this threat"
                if r == src:
                    story.append(name(abs_slot) + " · " + hint)
                friends.append(
                    [
                        name(abs_slot),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        hint,
                        pred["help"][i, r],
                        pred["alive"][i, r],
                        pred["late"][i, r],
                    ]
                )
            story.append(("T" if z["win"][a] == (killer < 5) else "CT") + " won")
            team = f"{name(killer)} killed {name(z['victim'][a])} {z['age'][a] / 64:.2f} s ago"
            side = "T" if killer < 5 else "CT"
            rate = (
                f"{side} win estimate {odds[i]:.0%} · With a teammate hit {yes[i, src]:.0%} · Without {no[i, src]:.0%}"
            )
            lines = f"before {(96 - z['age'][a]) / 64:.2f} s"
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
                metric={"Helper": 5, "Exposed": 6, "Alive": 6, "Late": 7}[kind],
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
    path = CACHE / "dueldesk_local" / "diopside.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "diopsidedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
