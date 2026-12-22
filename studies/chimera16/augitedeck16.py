"""Augite. Which possible gun death changes the estimated odds?

Review the highest branch variance per pause and two kinds of
finisher deaths. Each list keeps the first qualifying call per
round. The displayed round probabilities are conditional on
the victim's gun death alone. No future label is used to
choose a forecast. Development only, offline spectator review.
"""

import json

import numpy as np
import pandas as pd
from akaganeitedeck16 import CACHE, local, name
from akaganeitedeck16 import page as template
from augiteswing16 import branches
from crocidolitescore16 import OUT, development, read, targets, terms
from lepidocrocitescore16 import injury, person
from riebeckiteready16 import KIT


def page():
    s = template().replace("Akaganeite", "Augite").replace("Who takes damage?", "Whose next fight could matter most?")
    s = s.replace("Check each player after a kill", "Compare both possible outcomes")
    s = s.replace("Takes gun damage", "Gun death").replace("Dies to gunfire", "Gun death with surviving killer")
    s = s.replace("Wounded without gun death", "Gun death with fallen killer")
    return (
        s[: s.index("<p>Start 250")]
        + """<p>Pause 250 ms after the initial reading. Focus chooses the player
with the largest predicted variance between two round estimates. The player either dies to opposing
gunfire or avoids that outcome by the deadline, 1.5 seconds after the initial kill or round end.
Other lists require a named finisher to kill the named victim. Safe requires surviving 1.5 seconds
after that kill or until round end. Early and Late require a death from any cause within the same
reply window, respectively by the original deadline or after it. Bars refer to victims.
Round estimates condition on the victim's gun death alone. Neither estimate tells us what would
have happened if someone had played differently. Keep one call per round per list. Spectator only.</p>"""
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
    raw, odds, _, risk, yes, no, swing = branches(z, m, "strict")
    pred = terms(raw[:, :, :31])
    late = raw[:, :, 31:]
    early = pred["fall_pair"] - late
    with np.load(KIT) as f:
        held = f["names"][f["code"][m]]
    groups = []
    results = []
    for kind, cut in [("Focus", 0.4), ("Safe", 0.4), ("Early", 0.035), ("Late", 0.04)]:
        if kind == "Focus":
            which = swing.argmax(1)
            top = risk[np.arange(len(ix)), which]
        else:
            scores = {"Safe": pred["safe_pair"], "Early": early, "Late": late}[kind].reshape(len(ix), 50)
            which = scores.argmax(1)
            top = scores.max(1)
        sel = np.flatnonzero(top >= cut)
        calls = sel[np.unique(z["r"][ix[sel]], return_index=True)[1]]
        rows = []
        leads = []
        gaps = []
        hits = pairs = returned = 0
        for i in calls[np.argsort(-top[calls])]:
            a = ix[i]
            rec = frame.iloc[i]
            killer = z["killer"][a]
            if kind == "Focus":
                dst = which[i]
                peer = -1
                header = name(slots[i, dst])
                target = ""
                pick = "dies to opposing gunfire"
                hit = dead[i, dst] < 999
            else:
                dst, k = divmod(which[i], 5)
                peer = k + 5 * (dst < 5)
                header = name(slots[i, peer])
                target = name(slots[i, dst])
                note = {
                    "Safe": " and survives",
                    "Early": " and falls by the deadline",
                    "Late": " and falls after the deadline",
                }
                pick = "kills " + target + note[kind]
                match = lag[i, dst, k] < 999
                fallen = reply[i, dst, k] <= lag[i, dst, k] + 96
                later = reply[i, dst, k] > 96 - z["age"][a]
                if match:
                    pairs += 1
                    returned += int(fallen)
                hit = match and {"Safe": not fallen, "Early": fallen and not later, "Late": fallen and later}[kind]
                if hit and fallen:
                    gaps.append((reply[i, dst, k] - dead[i, dst]) / 64)
            if hit:
                hits += 1
                leads.append(dead[i, dst] / 64)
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
                        period = "after" if reply[i, r, fin] > 96 - z["age"][a] else "by"
                        hint += f" · Finisher fell {gap / 64:.3f} s later, {period} the deadline"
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
            focus = name(slots[i, dst])
            rate = f"{side} win estimate {odds[i]:.0%}"
            rate += f" · If {focus} dies to gunfire {yes[i, dst]:.0%} · Otherwise {no[i, dst]:.0%}"
            rows.append(
                dict(
                    meta=f"{rec.pair} · {rec['map']} · R{rec['round']} · Tick {z['tick'][a]}",
                    a=header,
                    b=target,
                    pick=pick,
                    p=top[i],
                    lines=f"initial deadline in {(96 - z['age'][a]) / 64:.2f} s",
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
                metric={"Focus": 5, "Safe": 6, "Early": 7, "Late": 7}[kind],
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
                delay=np.median(gaps) if gaps else np.nan,
                expected=avg,
                rate=hits / n,
                lead_seconds=np.median(leads),
                early=(np.array(leads) >= 0.25).sum(),
            )
        )
    path = CACHE / "dueldesk_local" / "augite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "augitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
