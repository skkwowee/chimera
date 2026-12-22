"""Enstatite. Offline spectator review of deaths without outgoing gun damage.

One call per round per list. Lead to the gun death on correct calls.
All estimates stop at the pause. Firing alone never counts as damage.
"""

import json

import numpy as np
import pandas as pd
from akaganeitedeck16 import CACHE, local, name
from akaganeitedeck16 import page as template
from enstatiteprice16 import FILE_OUT
from enstatitescore16 import FILE, OUT, PRIOR, conditions, development, exchange, models, read, terms
from riebeckiteready16 import KIT


def page():
    s = template().replace("Akaganeite", "Enstatite").replace("Who takes damage?", "Who falls without dealing damage?")
    s = s.replace("Check each player after a kill", "Review the angles before a player falls")
    s = s.replace("Takes gun damage", "Dies without a hit").replace(
        "Wounded without gun death", "Hits only others and dies"
    )
    return (
        s[: s.index("<p>Start 250")]
        + """<p>Pause 250 ms after the initial reading.
All calls require an opposing gun death by 1.5 seconds after the kill or round end.
Empty means no opposing gun damage dealt between pause and death. Other means the player hurt
someone but never hurt the killer. Cross requires multiple unflashed threats with a clear probe,
facing within 45 degrees and ready within 125 ms. Wide requires a pair at least 30 degrees apart.
Probes are spectator estimates. They cannot tell us what the player noticed.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = read()
    m = z["dt"] == 16
    ix = np.flatnonzero(m)
    frame = development()[0].iloc[z["r"][m]]
    slots = local(z)[m]
    masks = conditions(z, m)
    y, death, shot, hit, t = [v[m] for v in exchange(z)]
    actual = terms(y)
    raw = models(FILE, z, m, "strict")["flat"].astype(float)
    k = models(PRIOR, z, m, "strict")["split"][:, :, 10:20].astype(float).reshape(-1, 10, 5, 2).sum(3)
    a = np.concatenate([k, (1 - k.sum(2, keepdims=True)).clip(0, 1)], 2)
    pred = terms(raw * (a / raw.sum(3).clip(1e-35))[..., None])
    with np.load(FILE_OUT) as f:
        for key in ("r", "tick", "killer", "dt"):
            np.testing.assert_array_equal(f[key], z[key][m])
        odds = f["strict_prior"]
    with np.load(KIT) as f:
        held = f["names"][f["code"][m]]
    groups = []
    results = []
    for kind, cut, key, tag in [
        ("Empty", 0.35, "empty", "live"),
        ("Cross", 0.4, "death", "cross"),
        ("Wide", 0.4, "death", "wide"),
        ("Other", 0.12, "other", "live"),
    ]:
        v = pred[key] * masks[tag]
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
            header = name(slots[i, src])
            target = ""
            pick = {
                "empty": "dies without dealing gun damage",
                "death": "dies to gunfire",
                "other": "hits only other opponents and dies",
            }[key]
            ok = actual[key][i, src] > 0.5
            if ok:
                hits += 1
                leads.append(death[i, src] / 64)
            friends = []
            story = []
            for r, slot in enumerate(slots[i]):
                x = z["state"][a, slot]
                if x[5] <= 0:
                    continue
                gun = held[i, 1, slot] or "No item reported"
                flags = [f"{int(x[5])} HP", gun]
                if slot == killer:
                    flags.append("Initial killer")
                if x[14] > 0:
                    flags.append("Flash timer")
                if masks["cross"][i, r]:
                    flags.append("Wide" if masks["wide"][i, r] else "Cross")
                if masks["gap"][i, r]:
                    flags.append("Weapon gap")
                hint = f"Shot +{shot[i, r] / 64:.3f} s" if shot[i, r] < 999 else "No shot"

                def enemy(u, i=i, r=r):
                    return name(slots[i, u + 5 * (r < 5)])

                for u in np.argsort(hit[i, r]):
                    if hit[i, r, u] < 999:
                        hint += f" · Hit {enemy(u)} +{hit[i, r, u] / 64:.3f} s"
                if death[i, r] < 999:
                    hint += f" · Fell to {enemy(t[i, r].argmin())} +{death[i, r] / 64:.3f} s"
                else:
                    hint += " · No gun death"
                if r == src:
                    story.append(name(slot) + " · " + hint)
                friends.append(
                    [
                        name(slot),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        hint,
                        pred["empty"][i, r],
                        pred["death"][i, r],
                        pred["other"][i, r],
                    ]
                )
            story.append(("T" if z["win"][a] == (killer < 5) else "CT") + " won")
            team = f"{name(killer)} killed {name(z['victim'][a])} {z['age'][a] / 64:.2f} s ago"
            side = "T" if killer < 5 else "CT"
            rate = f"{side} win estimate {odds[i]:.0%}"
            lines = f"within {(96 - z['age'][a]) / 64:.2f} s"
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
                metric={"empty": 5, "death": 6, "other": 7}[key],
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
    path = CACHE / "dueldesk_local" / "enstatite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "enstatitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
