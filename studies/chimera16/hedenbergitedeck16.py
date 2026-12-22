"""Hedenbergite. First alert per list and round. Spectator only."""

import json

import numpy as np
import pandas as pd
from akaganeitedeck16 import CACHE, local, name
from akaganeitedeck16 import page as template
from hedenbergitejoin16 import FOE, OUT, development, forecast, problem, read, scores
from hedenbergitemodel16 import history, records
from hedenbergiteprice16 import baseline
from riebeckiteready16 import KIT


def page():
    s = template().replace("Akaganeite", "Hedenbergite").replace("Who takes damage?", "Who fires again?")
    s = s.replace("Check each player after a kill", "Follow the burst after a kill")
    s = s.replace("Takes gun damage", "Fires within 125 ms").replace("Dies to gunfire", "Hits opponent first")
    s = s.replace("Wounded without gun death", "Teammate hits first")
    return (
        s[: s.index("<p>Start 250")]
        + """<p>Look for a living player who fired without dealing opposing gun damage
in the 250 ms since the first reading. Fast calls another shot within 125 ms, in any direction.
Other excludes the initial killer from Fast. For damage, select one opponent per player by alignment
and estimated clear lines. First calls the player as the first to damage this opponent. Support calls
a teammate instead. Ties count. Stop at round end or 1.5 seconds after the initial kill.
Bars cover all living players. The opponent and estimates are for spectators.
The shot may have been deliberate cover. Its intended target is unknown.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = read()
    m = z["dt"] == 16
    ix = np.flatnonzero(m)
    frame = development()[0].iloc[z["r"][m]]
    slots = local(z)[m]
    j, _, masks = problem(z, m)
    j += FOE
    shot, hit = [v[m] for v in records(z)[1:3]]
    count = history(z)[3][m]
    damage = np.concatenate([hit[:, 5:].transpose(0, 2, 1), hit[:, :5].transpose(0, 2, 1)], 1)
    incoming = damage[np.arange(len(ix))[:, None], j]
    t = incoming.min(2)
    sources = (incoming == t[..., None]) & (t[..., None] < 999)
    self_ = np.eye(5, dtype=bool)[np.arange(10) % 5]
    pred = scores(forecast(z, m, "strict")["strike"])
    odds = baseline(z, m, "strict")[1]
    with np.load(KIT) as f:
        held = f["names"][f["code"][m]]
    groups = []
    results = []
    for kind, cut, key in [
        ("Fast", 0.85, "fast"),
        ("Other", 0.8, "fast"),
        ("First", 0.45, "me"),
        ("Support", 0.4, "ally"),
    ]:
        v = pred[key] * masks["other" if kind == "Other" else "miss"]
        truth = shot <= 8 if key == "fast" else (sources & (self_ if key == "me" else ~self_)).any(2)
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
            target = name(slots[i, j[i, src]]) if key != "fast" else ""
            pick = {
                "me": "hits " + target + " first",
                "ally": "has a teammate hit " + target + " first",
                "fast": "fires again",
            }[key]
            ok = truth[i, src]
            if ok:
                hits += 1
                leads.append((shot if key == "fast" else t)[i, src] / 64)
                ties += int(key != "fast" and sources[i, src].sum() > 1)
            friends = []
            story = []
            for r, slot in enumerate(slots[i]):
                x = z["state"][a, slot]
                if x[5] <= 0:
                    continue
                gun = held[i, 1, slot] or "No item reported"
                opponent = name(slots[i, j[i, r]])
                flags = [f"{int(x[5])} HP", gun, f"{count[i, r]} recent shots", "vs " + opponent]
                if masks["miss"][i, r]:
                    flags.append("No damage dealt")
                if slot == killer:
                    flags.append("Initial killer")
                if x[14] > 0:
                    flags.append("Flash timer")
                hint = f"Shot +{shot[i, r] / 64:.3f} s" if shot[i, r] < 999 else "No shot"
                if t[i, r] < 999:
                    who = " + ".join(name(slots[i, u + 5 * (r >= 5)]) for u in np.flatnonzero(sources[i, r]))
                    hint += f" · {who} hit {opponent} +{t[i, r] / 64:.3f} s"
                else:
                    hint += " · No gun damage to " + opponent
                if r == src:
                    story.append(name(slot) + " · " + hint)
                friends.append(
                    [
                        name(slot),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        hint,
                        pred["fast"][i, r],
                        pred["me"][i, r],
                        pred["ally"][i, r],
                    ]
                )
            story.append(("T" if z["win"][a] == (killer < 5) else "CT") + " won")
            team = f"{name(killer)} killed {name(z['victim'][a])} {z['age'][a] / 64:.2f} s ago"
            side = "T" if killer < 5 else "CT"
            rate = f"{side} win estimate {odds[i]:.0%}"
            lines = "within 125 ms" if key == "fast" else f"within {(96 - z['age'][a]) / 64:.2f} s"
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
                name=f"{kind} · ≥{cut:.0%}", rows=rows, hits=hits, avg=avg, metric={"fast": 5, "me": 6, "ally": 7}[key]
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
    path = CACHE / "dueldesk_local" / "hedenbergite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "hedenbergitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
