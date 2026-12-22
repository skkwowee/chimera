"""Riebeckite. Can a different opponent finish the kill?

Score one exact victim and finisher in each reading. The kill
need not be the first one after the pause. Safe and Fall check
any death of the new killer on the kill tick or within 96 more
ticks. Switch requires the new killer to be absent from all first
sources of opposing gun damage on this victim since the pause.
The model splits first-source ties fractionally. Each list keeps
the first call per round. Offline spectator development only.
"""

import json

import numpy as np
import pandas as pd
from akaganeitedeck16 import CACHE, local, name
from akaganeitedeck16 import page as template
from crocidolitescore16 import OUT, development, read, selected, targets, terms
from lepidocrocitescore16 import injury, person
from riebeckiteprice16 import OLD, SAVE, law
from riebeckiteready16 import FILE, KIT


def page():
    s = template().replace("Akaganeite", "Riebeckite").replace("Who takes damage?", "Who has the weapon ready?")
    s = s.replace("Check each player after a kill", "Follow the finisher through the reply")
    s = s.replace("Takes gun damage", "Gun death").replace("Dies to gunfire", "Gun death with surviving killer")
    s = s.replace("Wounded without gun death", "Gun death with fallen killer")
    return (
        s[: s.index("<p>Start 250")]
        + """<p>Pause 250 ms after the initial reading. Both names must match a gun
kill within 1.5 seconds of the opening kill or by round end. Other fights can happen in between.
Safe requires the finisher to stay alive for another 1.5 seconds or through round end.
Fall requires the finisher to die in that time, including on the kill tick, from any cause.
Switch requires someone else to have damaged this victim first after the pause.
We count first-source ties involving the finisher as misses for Switch. The bars refer to victims.
Each list keeps one call per round. The item is the active one at the pause.
A weapon may change before a shot. These forecasts use spectator information.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = read()
    m = z["dt"] == 16
    ix = np.flatnonzero(m)
    frame = development()[0].iloc[z["r"][m]]
    slots = local(z)[m]
    y, t, hp = injury(z)
    actual = person(y[m])
    t = t[m]
    hp = hp[m]
    _, lag, reply = targets(z)
    lag = lag[m]
    reply = reply[m]
    dead = lag.min(2)
    np.testing.assert_array_equal(dead < 999, actual["lost"] > 0)
    raw = selected(FILE, z, "strict", m, ["stage", "kit"])
    pred = terms(raw["kit"])
    switch = terms(raw["stage"])["switch_pair"]
    with np.load(KIT) as f:
        held = f["names"][f["code"][m]]
    cross = selected(OLD, z, "strict", m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
    with np.load(SAVE) as f:
        for key in ("r", "tick", "killer", "dt"):
            np.testing.assert_array_equal(z[key][m], f[key])
        odds = (f["strict_base_rates"] * law(raw["kit"], cross)).sum(1)
        prior = f["strict_base_state"]
    groups = []
    results = []
    for kind, cut in [("Finish", 0.45), ("Safe", 0.4), ("Fall", 0.08), ("Switch", 0.05)]:
        scores = {"Finish": pred["killer"], "Safe": pred["safe_pair"], "Fall": pred["fall_pair"], "Switch": switch}[
            kind
        ]
        scores = scores.reshape(len(ix), 50)
        which = scores.argmax(1)
        top = scores.max(1)
        sel = np.flatnonzero(top >= cut)
        calls = sel[np.unique(z["r"][ix[sel]], return_index=True)[1]]
        rows = []
        leads = []
        gaps = []
        hits = pairs = changed = returned = ties = 0
        for i in calls[np.argsort(-top[calls])]:
            a = ix[i]
            rec = frame.iloc[i]
            killer = z["killer"][a]
            dst, k = divmod(which[i], 5)
            peer = k + 5 * (dst < 5)
            header = name(slots[i, peer])
            target = name(slots[i, dst])
            note = {"Finish": "", "Safe": " and survives", "Fall": " then falls", "Switch": " after another attacker"}
            pick = "kills " + target + note[kind]
            match = lag[i, dst, k] < 999
            other = actual["source"][i, dst, k] == 0
            fallen = reply[i, dst, k] <= lag[i, dst, k] + 96
            if match:
                pairs += 1
                returned += int(fallen)
                changed += int(other)
                ties += int((actual["source"][i, dst, :5] > 0).sum() > 1)
            hit = match and {"Finish": True, "Safe": not fallen, "Fall": fallen, "Switch": other}[kind]
            if hit:
                hits += 1
                leads.append(dead[i, dst] / 64)
                if kind == "Fall":
                    gaps.append((reply[i, dst, k] - dead[i, dst]) / 64)
                if kind == "Switch":
                    gaps.append((dead[i, dst] - t[i, dst]) / 64)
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
                hint = "No gun damage"
                if t[i, r] < 999:
                    names = " + ".join(
                        name(slots[i, k + 5 * (r < 5)]) for k in np.flatnonzero(actual["source"][i, r, :5] > 0)
                    )
                    hint = f"{names} at +{t[i, r] / 64:.3f} s"
                    if dead[i, r] < 999:
                        hint += f" · Gun death +{dead[i, r] / 64:.3f} s"
                    else:
                        hint += f" · Lost {int(hp[i, r])} gun HP"
                if dead[i, r] < 999:
                    fin = lag[i, r].argmin()
                    src = fin + 5 * (r < 5)
                    hint += " by " + name(slots[i, src])
                    gap = reply[i, r, fin] - dead[i, r]
                    if gap <= 96:
                        hint += f" · Finisher fell {gap / 64:.3f} s later"
                    else:
                        hint += " · Finisher survived the reply"
                if r in (dst, peer):
                    story.append(f"{name(j)} · " + hint)
                friends.append(
                    [
                        name(j),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        hint,
                        pred["death"][i, r],
                        pred["safe"][i, r],
                        pred["fallen"][i, r],
                    ]
                )
            story.append(("T" if z["win"][a] == (killer < 5) else "CT") + " won")
            team = f"{name(killer)} killed {name(z['victim'][a])} {z['age'][a] / 64:.2f} s ago"
            side = "T" if killer < 5 else "CT"
            rate = f"{side} round estimate · State {prior[i]:.1%} · With finishes {odds[i]:.1%}"
            rows.append(
                dict(
                    meta=f"{rec.pair} · {rec['map']} · R{rec['round']} · Tick {z['tick'][a]}",
                    a=header,
                    b=target,
                    pick=pick,
                    p=top[i],
                    lines=f"within {(96 - z['age'][a]) / 64:.2f} s",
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
                metric={"Finish": 5, "Safe": 6, "Fall": 7, "Switch": 5}[kind],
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
                pairs=pairs,
                returned=returned,
                changed=changed,
                ties=ties,
                delay=np.median(gaps) if gaps else np.nan,
                expected=avg,
                rate=hits / n,
                lead_seconds=np.median(leads),
                early=(np.array(leads) >= 0.25).sum(),
            )
        )
    path = CACHE / "dueldesk_local" / "riebeckite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "riebeckitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
