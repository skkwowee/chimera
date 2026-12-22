"""Scorodite. Spectator review of the first death after a wound.

First qualifying alarm per round and task. A named helper kills the
shooter while the injured teammate is alive. The trade call names
the player making the first kill and forecasts that player's death
to an ally of the victim. Absolute deadline +128 from the injury.
"""

import json

import numpy as np
import pandas as pd
from rhodonitedeck16 import PAGE, name
from scoroditefire16 import FILE, OUT, development, read
from scoroditelean16 import FILE as SMALL


def page():
    s = PAGE.replace("Rhodonite", "Scorodite").replace("Who survives the next duel?", "Who survives the wound?")

    def swap(a, b, t):
        nonlocal s
        s = s[: s.index(a)] + t + s[s.index(b, s.index(a)) :]

    swap(
        "<option value=5>",
        "<option value=3>",
        """<option value=5>First kill of either player</option>
<option value=6>First kill then traded</option><option value=7>First kill with opposite endpoint down alone</option>""",
    )
    swap(
        "<p>The first unique",
        "</details>",
        """<p>Start at a nonlethal wound and watch until two seconds after it or earlier round end.
Pick the first of these two players to die. Helper means a teammate kills the shooter before the injured player dies.
Trade requires a distinct teammate to kill the killer within 1.5 seconds and inside the deadline.
First qualifying call per round. Slot risks use the timing model. Survival uses the smaller network.
These are spectator estimates. Possible lines and reported sounds cannot establish awareness.</p>""",
    )
    swap("const titles=", "data.forEach", "const titles=data.map(g=>g.name)\n")
    swap(
        " el('team').textContent",
        " el('players').replaceChildren",
        """ el('team').textContent=c.team
 el('odds').textContent='Estimated lines and crosshair offsets refer to the opposing duelist.'
""",
    )
    s = s.replace("Given this pair", "By two seconds").replace(
        "[5,7,8,9,11,12,13][+el('mode').value]", "data[+el('mode').value].metric"
    )
    return s


def generate(z, d, q, l):
    n = len(q)
    p = q[:, 9:21].reshape(n, 2, 6)
    trade = q[:, 21:33].reshape(n, 2, 6)
    alone = q[:, 33:45].reshape(n, 2, 6)
    idx = np.arange(n)
    helper = p[:, 1, 1:5].argmax(1) + 7
    killer = trade[:, :, :5].reshape(n, 10).argmax(1)
    killer = killer + killer // 5
    tests = [("Help", 0.12, helper, p, 5), ("Trade", 0.09, killer, trade, 6)]
    groups = []
    for age in (0, 8, 16):
        for task, cut, choice, mass, metric in tests:
            prob = mass.reshape(n, 12)[idx, choice]
            use = np.flatnonzero((z["age"] == age) & (prob >= cut))
            take = use[np.unique(z["r"][use], return_index=True)[1]]
            rows = []
            for t in take[np.argsort(-prob[take])]:
                a, b = divmod(choice[t], 6)
                k = z["order"][t, a, b]
                ok = z["code"][t, a, b] and (task == "Help" or z["trade"][t])
                r = d.iloc[z["r"][t]]
                i, j = z["i"][t], z["j"][t]
                tick = z["tick"][t] + age
                friends = []
                for side, slot in zip(*np.where(z["use"][t]), strict=True):
                    num = z["order"][t, side, slot]
                    act = z["activity"][t, side, slot]
                    line = "line" if z["loc"][t, side, slot, 4] else "blocked"
                    note = f"{line} · {act[10]:.1f}° · {int(act[9])} shots in ½ s"
                    hit = "First killer" if z["code"][t, side, slot] else ""
                    friends.append(
                        [
                            name(num),
                            note,
                            act[0] / 100,
                            min(1, act[2] / 10000),
                            hit,
                            p[t, side, slot],
                            trade[t, side, slot],
                            alone[t, side, slot],
                        ]
                    )
                lead = (z["pair"][t].min() - age) / 64
                end = []
                for slot, lag in zip([j, i], z["pair"][t], strict=True):
                    end.append(name(slot) + (" lives" if lag > 128 else f" falls at +{(lag - age) / 64:.2f} s"))
                result = " · ".join(end) + (" · Traded" if z["trade"][t] else "")
                result += " · Wounded side won" if z["win"][t] else " · Wounded side lost"
                rows.append(
                    dict(
                        meta=f"{r.pair} · {r['map']} · R{r['round']} · Tick {tick}",
                        a=name(k),
                        b=name(j),
                        pick="Answers in time" if task == "Help" else "Gets first kill and is traded",
                        lines=f"{name(i)} wounded {name(j)} {age / 64:.3f} s ago",
                        law=l[t, :4].tolist(),
                        team=f"{name(i)} is the hitter · {name(j)} is injured",
                        p=prob[t],
                        friends=friends,
                        result=result,
                        ok=bool(ok),
                        lead=lead,
                    )
                )
            hit = [r["lead"] for r in rows if r["ok"]]
            assert 0 < len(hit) < len(rows)
            avg = prob[take].mean()
            groups.append(
                dict(name=f"{task} ≥{cut:.0%} · +{age} ticks", metric=metric, avg=avg, rows=rows, hits=len(hit))
            )
            yield dict(
                age=age,
                task=task,
                cut=cut,
                n=len(rows),
                hits=len(hit),
                miss=len(rows) - len(hit),
                rounds=len(np.unique(z["r"][z["age"] == age])),
                pred=avg,
                observed=len(hit) / len(rows),
                median=np.median(hit),
                early=sum(v >= 1 for v in hit),
            )
    path = OUT / "dueldesk_local" / "scorodite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))


if __name__ == "__main__":
    z = read()
    with np.load(FILE) as f, np.load(SMALL) as g:
        q = f["strict_race"].astype(float) / 65535
        l = g["strict_long"].astype(float) / 65535
    df = pd.DataFrame(generate(z, development()[0], q, l))
    df.to_csv(OUT / "scoroditedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))
