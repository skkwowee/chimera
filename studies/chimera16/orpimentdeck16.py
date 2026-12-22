"""Orpiment. Offline development review of 20-second plant alerts."""

import json

import numpy as np
import pandas as pd
from hemimorphiteroute16 import FILE, OUT, injuries
from orpimentbank16 import read
from orpimentscore16 import FILE as PRED
from rhodonitedeck16 import PAGE, name


def page():
    s = PAGE.replace("Rhodonite", "Orpiment").replace("Who survives the next duel?", "Will T plant in 20 seconds?")

    def swap(a, b, t):
        nonlocal s
        s = s[: s.index(a)] + t + s[s.index(b, s.index(a)) :]

    swap(
        "<option value=5>",
        "<option value=3>",
        """<option value=5>Site A proximity</option>
<option value=6>Site B proximity</option><option value=7>Survival of each duelist</option>""",
    )
    swap(
        "<p>The first unique",
        "</details>",
        """<p>At 250 ms after a wound, both players must still be alive and the
round active and preplant. Review the first qualifying clock per round. A T elimination win
without a plant counts as a miss. A teammate loss counts at most once per side outside the duel.
The main forecast averages three plant estimates. The race model separately estimates early endings.
Static routes approximate access. Carrier flags are sampled at impact and can be stale.
Proximity halves at about 485 map units. Only the duelists have individual survival predictions.
These are spectator estimates. No inference about perception or communication.</p>""",
    )
    swap("const titles=", "data.forEach", "const titles=data.map(g=>g.name)\n")
    swap(
        " el('bins').textContent",
        " el('players').replaceChildren",
        """ el('bins').textContent=c.team
 el('team').textContent=c.odds
 el('odds').textContent='Route distances are in map units. C4 marks the carrier at impact.'
""",
    )
    s = s.replace("[5,7,8,9,11,12,13][+el('mode').value]", "5")
    s = s.replace("div.children[2].textContent=pct(p)", "div.children[2].textContent=p<0?'—':pct(p)")
    return s.replace("style.width=pct(p)", "style.width=pct(Math.max(0,p))")


def main():
    with np.load(FILE) as f:
        q = dict(f)
    with np.load(PRED) as f:
        np.testing.assert_array_equal(q["tick"], f["tick"])
        np.testing.assert_array_equal(q["r"], f["r"])
        q["old"] = q["win"]
        q["plant"] = f["plant"]
        q["phase"] = f["phase"]
        q["t_win"] = f["win"]
    bank = read()
    d, t = injuries()
    u = (t["pair"] > 16).all(1) & (t["remaining"] > 16) & (t["tick"] + 16 < t["plant"])
    u &= ((t["x"][:, 4, :, 5] > 0) == ((t["now"][:, :, 5] > 0) & (t["lag"] > 16))).all(1)
    z = {k: v[u] for k, v in t.items()}
    np.testing.assert_array_equal(z["r"], q["r"])
    np.testing.assert_array_equal(z["tick"] + 16, q["tick"])
    groups = []
    results = []

    def pct(x):
        return f"{x:.1%}"

    for cut in (0.65, 0.8, 0.90):
        sel = np.flatnonzero(q["plant"] >= cut)
        calls = sel[np.unique(q["r"][sel], return_index=True)[1]]
        rows = []
        for i in calls[np.argsort(-q["plant"][calls])]:
            ok = q["actual"][i]
            a, b = z["i"][i], z["j"][i]
            rec = d.iloc[z["r"][i]]
            p = q["law"][i]
            outside = p.sum(0)
            fate = p.sum(1)
            friends = []
            x = z["x"][i, 4]
            for j in np.flatnonzero(x[:, 5] > 0):
                d1, d2 = q["dist"][i, :, j]
                note = f"A {d1:.0f} · B {d2:.0f}" + (" · C4" if z["kit"][i, j, 0] > 0 else "")
                lag = z["lag"][i, j]
                line = f"Fell at +{(lag - 16) / 64:.2f} s" if lag <= 128 else "Lived through duel window"
                survive = fate[0] + fate[1] if j == a else fate[0] + fate[2] if j == b else -1
                friends.append(
                    [
                        name(j),
                        note,
                        x[j, 5] / 100,
                        min(1, x[j, 7] / 10000),
                        line,
                        np.exp(-d1 / 700),
                        np.exp(-d2 / 700),
                        survive,
                    ]
                )
            won = "T" if z["win"][i] == (b < 5) else "CT"
            result = (f"Plant at +{q['lead'][i] / 64:.2f} s" if ok else "No plant within 20 seconds") + f" · {won} won"
            phase = q["phase"][i]
            team = f"T win {pct(q['t_win'][i])} · Race model, before a plant · "
            team += f"T close {pct(phase[1])} · CT close {pct(phase[2] + phase[3])} · Still open {pct(phase[4])}"
            if not ok and bank["case"][i] != 4:
                result += f" at +{bank['clock'][i] / 64:.2f} s"
            odds = f"Extra loss by wound +2 s · Wounded side {pct(outside[1] + outside[3])} · "
            rows.append(
                dict(
                    meta=f"{rec.pair} · {rec['map']} · R{rec['round']} · Tick {q['tick'][i]}",
                    a=name(a),
                    b=name(b),
                    pick="Wounded " + name(b),
                    p=q["plant"][i],
                    lines="plant within 20 s",
                    team=team,
                    odds=odds + "Shooter side " + pct(outside[2] + outside[3]),
                    friends=friends,
                    result=result,
                    ok=bool(ok),
                )
            )
        hits = q["actual"][calls]
        lead = q["lead"][calls][hits] / 64
        assert 0 < hits.sum() < len(calls)
        avg = q["plant"][calls].mean()
        groups.append(dict(name=f"Plant ≥{cut:.0%}", rows=rows, hits=int(hits.sum()), avg=avg))
        results.append(
            dict(
                cut=cut,
                n=len(calls),
                rounds=len(np.unique(q["r"])),
                hits=hits.sum(),
                miss=(~hits).sum(),
                expected=avg,
                rate=hits.mean(),
                median=np.median(lead),
                five=(lead >= 5).sum(),
                ten=(lead >= 10).sum(),
            )
        )
    path = OUT / "dueldesk_local" / "orpiment.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "orpimentdeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
