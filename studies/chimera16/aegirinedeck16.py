"""Aegirine. Can a teammate hit the threat first?

Offline development only. A correct call includes any tied first
source and any tied first victim. First call per list per round.
The opponent is chosen before scoring, using spectator data.
"""

import json

import numpy as np
import pandas as pd
from aegirinegain16 import LONG, injury
from aegirinehelp16 import OUT, RACE, combine, development, models, problem, read, summary
from akaganeitedeck16 import CACHE, local, name
from akaganeitedeck16 import page as template
from riebeckiteprice16 import OLD, SAVE, law, selected
from riebeckiteready16 import KIT


def page():
    s = template().replace("Akaganeite", "Aegirine").replace("Who takes damage?", "Who gets hit first?")
    s = s.replace("Check each player after a kill", "Look for a teammate covering the exchange")
    s = s.replace("Takes gun damage", "Takes damage first").replace("Dies to gunfire", "Hits opponent first")
    s = s.replace("Wounded without gun death", "Ally hits opponent first")
    return (
        s[: s.index("<p>Start 250")]
        + """<p>For each player choose one opposing threat by weapon readiness,
aim and estimated sightline. Check which of the two first takes opposing gun damage. Stop at round end
or 1.5 seconds from the original kill. Helper names the teammate who hits the threat first. Exposed
adds an estimated clear probe and a ready, unflashed threat facing within 45 degrees. Self means
the player hits the threat first. Risk means the player takes damage first from anyone.
A tie counts if it includes the forecast. Each list keeps one call per round. Bars cover all helpers.
These spectator estimates do not establish awareness or intent.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = read()
    m = z["dt"] == 16
    ix = np.flatnonzero(m)
    frame = development()[0].iloc[z["r"][m]]
    slots = local(z)[m]
    j, y, time, masks = problem(z, m)
    pred = summary(combine(models(RACE, z, m, "strict")["time_race"].astype(float), j, masks["all"]), j)
    actual = summary(y, j)
    raw = models(LONG, z, m, "strict")["plain"].astype(float)
    harm, first, _ = injury(z)
    first = first[m]
    source = harm[m, :, :15].reshape(-1, 10, 5, 3).sum(3)
    with np.load(KIT) as f:
        held = f["names"][f["code"][m]]
    cross = selected(OLD, z, "strict", m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
    with np.load(SAVE) as f:
        for key in ("r", "tick", "killer", "dt"):
            np.testing.assert_array_equal(z[key][m], f[key])
        odds = (f["strict_base_rates"] * law(raw, cross)).sum(1)
        prior = f["strict_base_state"]
    groups = []
    results = []
    for kind, cut in [("Helper", 0.55), ("Exposed", 0.18), ("Self", 0.45), ("Risk", 0.65)]:
        task = {"Helper": "specific", "Exposed": "specific", "Self": "self", "Risk": "risk"}[kind]
        v = pred[task]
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
            if task == "specific":
                src, k = divmod(which[i], 5)
                helper = k + 5 * (src >= 5)
                hit = actual[task][i, src, k] > 0
            else:
                src = which[i]
                hit = actual[task][i, src] > 0
            dst = j[i, src]
            header = name(slots[i, src])
            target = name(slots[i, dst])
            if task == "specific":
                pick = name(slots[i, helper]) + " hits " + target + " first"
            elif task == "risk":
                pick = "takes damage before " + target
            else:
                pick = "hits " + target + " first"
            if hit:
                hits += 1
                leads.append(time[i, src] / 64)
                ties += int(first[i, src] == first[i, dst])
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
                hint = "No opposing gun damage taken"
                if first[i, r] < 999:
                    attackers = " + ".join(name(slots[i, u + 5 * (r < 5)]) for u in np.flatnonzero(source[i, r] > 0))
                    hint = f"Hit by {attackers} +{first[i, r] / 64:.3f} s"
                if r in (src, dst):
                    story.append(name(abs_slot) + " · " + hint)
                friends.append(
                    [
                        name(abs_slot),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        hint,
                        pred["risk"][i, r],
                        pred["self"][i, r],
                        pred["helper"][i, r],
                    ]
                )
            story.append(("T" if z["win"][a] == (killer < 5) else "CT") + " won")
            team = f"{name(killer)} killed {name(z['victim'][a])} {z['age'][a] / 64:.2f} s ago"
            side = "T" if killer < 5 else "CT"
            rate = f"{side} round estimate · State {prior[i]:.1%} · With finishes {odds[i]:.1%}"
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
                metric={"Helper": 7, "Exposed": 7, "Self": 6, "Risk": 5}[kind],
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
    path = CACHE / "dueldesk_local" / "aegirine.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "aegirinedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
