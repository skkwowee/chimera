"""Arfvedsonite. Watch each shooter's clock, target and reply.

First qualifying pause per list per round. Score any target in a
first-hit tie. Use the flat joint forecast with separate held firing
probabilities while preserving target and fate probabilities.
Offline spectator development only.
"""

import json

import numpy as np
import pandas as pd
from akaganeitedeck16 import CACHE, local, name
from akaganeitedeck16 import page as template
from arfvedsonitefuse16 import FILE, FULL, OUT, PRIOR, development, fuse, read, records, terms
from riebeckiteprice16 import OLD, SAVE, law, selected
from riebeckiteready16 import KIT


def page():
    s = template().replace("Akaganeite", "Arfvedsonite").replace("Who takes damage?", "Who fires in the next 125 ms?")
    s = s.replace("Check each player after a kill", "Follow each shooter through the exchange")
    s = s.replace("Takes gun damage", "Fires in 125 ms").replace("Dies to gunfire", "Fires early and deals damage")
    s = s.replace("Wounded without gun death", "Finishes first target and survives")
    return (
        s[: s.index("<p>Start 250")]
        + """<p>Pause 250 ms after the first reading of a kill. Fire requires
a recorded gunshot within eight ticks. Contact adds the named first opponent damaged by this shooter
before 1.5 seconds from the initial kill or round end. The shot need not cause the damage.
Safe and Fall require the shooter to kill their first damage target in that window, regardless of shot timing.
Safe means surviving another 1.5 seconds or through round end. Fall counts any death in that time,
including on the kill tick. A tie counts if the target is among the first. Bars cover all targets.
Each list keeps one call per round. The round estimate uses separate forecasts for victims.
These are spectator estimates. The replay cannot tell us what a player noticed.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = read()
    m = z["dt"] == 16
    ix = np.flatnonzero(m)
    frame = development()[0].iloc[z["r"][m]]
    slots = local(z)[m]
    _, shot, damage, kill, end = records(z)
    shot, damage, kill, end = (v[m] for v in (shot, damage, kill, end))
    first = damage.min(2)
    with np.load(FILE) as f, np.load(FULL) as g, np.load(KIT) as h:
        for k in ("r", "tick", "killer", "dt"):
            for file in (f, g):
                np.testing.assert_array_equal(z[k][m], file[k])
            np.testing.assert_array_equal(z[k], h[k])
        pred = terms(fuse(f["strict_flat"], g["strict_edge"], True))
        held = h["names"][h["code"][m]]
    raw = selected(PRIOR, z, "strict", m, ["kit"])
    cross = selected(OLD, z, "strict", m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
    with np.load(SAVE) as f:
        for key in ("r", "tick", "killer", "dt"):
            np.testing.assert_array_equal(z[key][m], f[key])
        odds = (f["strict_base_rates"] * law(raw["kit"], cross)).sum(1)
        prior = f["strict_base_state"]
    groups = []
    results = []
    early = pred["early"].sum(2)
    safe = pred["safe"].sum(2)
    for kind, cut in [("Fire", 0.75), ("Contact", 0.35), ("Safe", 0.4), ("Fall", 0.08)]:
        scores = {"Fire": pred["fire"], "Contact": pred["early"], "Safe": pred["safe"], "Fall": pred["fall"]}[kind]
        scores = scores.reshape(len(ix), -1)
        which = scores.argmax(1)
        top = scores.max(1)
        sel = np.flatnonzero(top >= cut)
        calls = sel[np.unique(z["r"][ix[sel]], return_index=True)[1]]
        rows = []
        leads = []
        shots = []
        hits = ties = 0
        for i in calls[np.argsort(-top[calls])]:
            a = ix[i]
            rec = frame.iloc[i]
            killer = z["killer"][a]
            if kind == "Fire":
                src = which[i]
                target = ""
                pick = "fires"
                hit = shot[i, src] <= 8
                lag = shot[i, src]
            else:
                src, k = divmod(which[i], 5)
                dst = k + 5 * (src < 5)
                target = name(slots[i, dst])
                match = first[i, src] < 999 and first[i, src] == damage[i, src, k]
                ties += int(match and (damage[i, src] == first[i, src]).sum() > 1)
                if kind == "Contact":
                    pick = "fires early and hits " + target + " first"
                    hit = match and shot[i, src] <= 8
                    lag = max(shot[i, src], first[i, src])
                else:
                    pick = "kills first target " + target + (" and survives" if kind == "Safe" else " then falls")
                    lag = kill[i, src, k]
                    hit = match and lag < 999 and (end[i, src] <= lag + 96) == (kind == "Fall")
            header = name(slots[i, src])
            if hit:
                hits += 1
                leads.append(lag / 64)
                if shot[i, src] < 999:
                    shots.append(shot[i, src] / 64)
            friends = []
            story = []
            for r, j in enumerate(slots[i]):
                x = z["state"][a, j]
                if x[5] <= 0:
                    continue
                gun = held[i, 1, j] or "No item reported"
                flags = [f"{int(x[5])} HP", gun]
                if held[i, 0, j] != held[i, 1, j]:
                    flags.append("Item changed")
                if x[9] > 0:
                    flags.append("Reload")
                if j == killer:
                    flags.append("Initial killer")
                if x[14] > 0:
                    flags.append("Flash timer")
                hint = f"Shot +{shot[i, r] / 64:.3f} s" if shot[i, r] < 999 else "No shot recorded"
                if first[i, r] < 999:
                    for u in np.flatnonzero(damage[i, r] == first[i, r]):
                        peer = name(slots[i, u + 5 * (r < 5)])
                        hint += f" · Hit {peer} +{first[i, r] / 64:.3f} s"
                        if kill[i, r, u] < 999:
                            hint += f" · Killed {peer} +{kill[i, r, u] / 64:.3f} s"
                            gap = end[i, r] - kill[i, r, u]
                            hint += f" · Fell {gap / 64:.3f} s later" if gap <= 96 else " · Survived reply"
                else:
                    hint += " · No opposing gun damage dealt"
                if r == src:
                    story.append(f"{name(j)} · " + hint)
                friends.append(
                    [
                        name(j),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        hint,
                        pred["fire"][i, r],
                        early[i, r],
                        safe[i, r],
                    ]
                )
            story.append(("T" if z["win"][a] == (killer < 5) else "CT") + " won")
            team = f"{name(killer)} killed {name(z['victim'][a])} {z['age'][a] / 64:.2f} s ago"
            side = "T" if killer < 5 else "CT"
            rate = f"{side} round estimate · State {prior[i]:.1%} · With finishes {odds[i]:.1%}"
            lines = "shot in 125 ms" if kind == "Fire" else f"damage window {(96 - z['age'][a]) / 64:.2f} s"
            if kind == "Contact":
                lines = "shot in 125 ms · " + lines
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
                metric={"Fire": 5, "Contact": 6, "Safe": 7, "Fall": 5}[kind],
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
                shot_seconds=np.median(shots) if shots else np.nan,
                expected=avg,
                rate=hits / n,
                lead_seconds=np.median(leads),
                early=(np.array(leads) >= 0.25).sum(),
            )
        )
    path = CACHE / "dueldesk_local" / "arfvedsonite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "arfvedsonitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
