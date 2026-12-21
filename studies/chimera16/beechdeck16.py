"""When a teammate falls, how soon can you trade and get back out?

First qualifying helper per development round, with no recent sight
estimate or gunfire. Compare a different series at similar friendly
spacing and kit. The projection uses public rosters and assumed shared
teammate information. Display only friendly paths and anonymous sound
estimates. No unseen enemy is drawn or identified. The answer panel
uses events through 128 ticks after the teammate death or round end.
"""

import json

import numpy as np
import pandas as pd
from cedarview16 import first
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from refugegrid16 import read
from scipy.spatial.distance import cdist
from sprucedeck16 import MODES as OLD
from sprucedeck16 import page as shell
from tarndeck16 import role

MODES = ["Fire and fall · 15%", "Trade · 20%", "Trade and live · 20%", "Later exchange · 30%"]


def page():
    s = shell()
    for before, after in zip(OLD, MODES, strict=True):
        s = s.replace(f">{before}</option>", f">{after}</option>")
    s = s.replace("Before you see contact", "After a teammate falls")
    s = s.replace("Can you help before you’re exposed?", "Can you trade and get back to cover?")
    s = s.replace("POSSIBLE SOUNDS · 0.5s", "POSSIBLE SOUNDS · 0.375s").replace("−0.5s", "−0.375s")
    s = s.replace("repeat(4,1fr)", "repeat(3,1fr)").replace("j>=4?'shot'", "j>=3?'shot'")
    s = s.replace("Compare forecasts", "Break down the forecast")
    s = s.replace('<p id="ally"></p>', """<p id="ally"></p><div id="decisions"></div>""")
    s = s.replace(
        " el('check').textContent",
        """
 el('decisions').innerHTML=['You fire','Trade','Trade and live','Fire and fall'].map((label,j)=>
 '<div class="race"><span>'+label+'</span><div><b style="width:'+100*c.laws[j]+'%"></b></div>'+
 '<span>'+pct(c.laws[j])+'</span></div>').join('');
 el('check').textContent""",
    )
    s = s.replace(
        "#route{min-width:0}",
        """#route{min-width:0}
.race{display:grid;grid-template-columns:110px 1fr 46px;gap:6px;align-items:center;font-size:14px}
.race span:last-child{text-align:right}.race div{height:6px;background:#354957;border-radius:5px}
.race b{display:block;height:6px;background:#a0e7c5;border-radius:5px}
.race:last-child b{background:#efba73}""",
    )
    s = s.replace(
        "g.median.toFixed(1)+' seconds.'",
        "g.median.toFixed(2)+' s. In '+g.early+' matches, your first shot or hit was over half a second away.'",
    )
    s = (
        s[: s.index("<p>Pause the instant")]
        + """
<p>Pause one to eight ticks after an ally dies from gunfire. You have no recent shot or
estimated sight. Your heading points up. The teammate stops at their last live sample.
The diagram omits walls and height. Each gold or blue bar marks possible footsteps or
gunfire during an eighth of a second. Friendly sound sources can mask these estimates.
The model assumes shared friendly information. It cannot tell what you heard.</p>
<p>Check the two seconds after the death, or until round end. A trade means you kill
the opponent responsible and survive that tick. Trade and live requires surviving
the whole window. Fire and fall means you shoot, then die without trading.
A shot may be unrelated. Later exchange requires your first incoming or outgoing
gun damage after tick 32 and no shot through tick 16. Timings start at the pause.
There are 64 ticks per second.</p>
<p>The bars overlap. The model first estimates whether you will shoot. It then
uses similar firing situations to estimate the outcomes. This cannot tell you
what would happen if you chose to shoot. Compare the same drill in another
series before judging a decision. Each list includes its first case per round.</p></main>
"""
        + s[s.index("<script>") :]
    )
    assert "j>=3?'shot'" in s and "el('decisions').innerHTML" in s and all(v in s for v in MODES)
    return s


def match(t, idx, series):
    def a(key):
        return t[key][idx].astype(float)

    x = np.c_[
        a("hp") / 50,
        a("speed") / 150,
        a("gap") / 300,
        a("turn").clip(max=60) / 30,
        a("ready"),
        a("allies") / 2,
        a("foes") / 2,
        a("spacing").clip(max=1000) / 500,
        a("step24") / 2,
        a("gun24") / 2,
        a("flash"),
        a("age") / 48,
    ]
    cost = cdist(x, x)
    g = series[t["r"][idx]]
    cost[g[:, None] == g] = np.inf
    near = cost.argmin(1)
    assert (g[near] != g).all()
    return near


def main():
    d = development()[0]
    with np.load(OUT / "beechview-local.npz") as f:
        t = dict(f)
    z = read()
    r, i, j, e = t["r"], t["i"], t["j"], t["e"]
    allowed = t["blind"]
    assert ((i != j) & (i // 5 == j // 5)).all()
    assert not (allowed & (t["seen"] | t["prev_seen"] | ~t["quiet"])).any()
    with np.load(OUT / "cedarview-cues-local.npz") as f:
        k = np.searchsorted(f["e"], e)
        np.testing.assert_array_equal(f["e"][k], e)
        bits = f["heard"][k, i, :, ::-1]
        np.testing.assert_array_equal(bits[:, 0].sum(1), t["step24"])
        np.testing.assert_array_equal(bits[:, 1].sum(1), t["gun24"])
        cues = bits.reshape(len(e), 6)
    calls = [
        ("failed", "selfdeath", 0.15, "you fire and fall without trading"),
        ("trade", "wait", 0.20, "you trade the kill"),
        ("success", "wait", 0.20, "you trade and survive the window"),
        ("warning", "exchange", 0.30, "you exchange damage later"),
    ]
    rows, cases, answers = [], [], []
    for mode, (key, lag, cut, desc) in enumerate(calls):
        p = t[("factor_" if mode < 3 else "p_") + key]
        good = t[key]
        elig = np.flatnonzero(allowed & (p >= cut))
        ids = elig[first(r[elig], t["clock"][elig], p[elig])]
        x = ids[good[ids]]
        delay = t[lag][x]
        start = np.minimum(t["fire"][x], t["exchange"][x])
        assert (delay >= 1).all() and (delay <= 128).all() and (start <= delay).all()
        lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(r[allowed])),
                n=len(ids),
                hits=len(x),
                false=len(ids) - len(x),
                forecast=float(p[ids].mean()),
                rate=len(x) / len(ids),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(delay) / 64),
                half=int((delay > 32).sum()),
                one=int((delay > 64).sum()),
                early=int((start > 32).sum()),
                decision=float(np.median(start) / 64),
                win=int(t["won"][ids].sum()),
            )
        )
        order = ids[np.argsort(-p[ids], kind="stable")]
        similar = match(t, order, d.series.to_numpy()) + len(cases)
        shown = set()
        for a, near in zip(order, similar, strict=True):
            who, ally = i[a], j[a]
            s = e[a]
            entry = d.iloc[r[a]]
            age = int(t["age"][a])
            since = int(t["clock"][a] - t["death"][a])
            assert 1 <= since <= 8
            ticks = [-64, -32, -8, age - 8, age]
            ix = np.searchsorted(z["off"], ticks)
            np.testing.assert_array_equal(z["off"][ix], ticks)
            h = z["x"][s, ix].copy()[None]
            if t["tick"][a] == t["death"][a]:
                h[0, 3, ally] = z["x"][s, np.searchsorted(z["off"], -1), ally]
            assert h[0, 3, ally, 5] > 0 and h[0, 4, ally, 5] == 0
            h[0, 4, ally] = h[0, 3, ally]
            traj, gap, diff = trails(h, 0, who, ally)
            state = "No recent estimated visual contact."
            if t["flash"][a]:
                state += " Check flash impairment."
            elif not t["ready"][a]:
                state += " Check your clip and reload."
            teammate = t["near"][a]
            if teammate >= 0:
                assert teammate != who and teammate != ally and teammate // 5 == who // 5
                prompt = f"{role(teammate)} is about {t['spacing'][a]:.0f} units away. Can you cover each other?"
            else:
                prompt = "You are the last player on your side. Where could you disengage?"
            laws = [float(t[k][a]) for k in ("p_engaged", "factor_trade", "factor_success", "factor_failed")]
            assert all(0 <= v <= 1 for v in laws)
            if mode < 3:
                ranking = (
                    f"Shot estimate {laws[0]:.1%}. Outcome among modeled firing cases {t['given_' + key][a]:.1%}. "
                    f"Combined {p[a]:.1%}. Direct estimate {t['p_' + key][a]:.1%}."
                )
            else:
                ranking = (
                    f"With individual sound estimates {p[a]:.1%}. With team sound totals {t['pool_warning'][a]:.1%}."
                )
            seconds = (t["clock"][a] - z["start"][s]) / 64
            cases.append(
                dict(
                    mode=mode,
                    ranking=ranking,
                    labels=[f"{(v - age) / 64:+.3f}s" for v in ticks[:4]] + ["Pause"],
                    near=int(near),
                    forecast=desc,
                    match=" vs ".join(x.upper() for x in entry.pair.split("|")),
                    meta=f"{entry['map'].title()} · Round {entry['round']} · {seconds:.2f}s after freeze",
                    play=f"You’re {role(who)} with {t['hp'][a]:.0f} HP. {role(ally)} died {since} ticks ago.",
                    state=state,
                    p=float(p[a]),
                    cues=cues[a].astype(int).tolist(),
                    trails=traj,
                    gap=gap,
                    diff=diff,
                    ally=role(ally),
                    prompt=prompt,
                    live=False,
                    laws=laws,
                    note=f"You turned {t['turn'][a]:.0f}° in 0.125 seconds. What cover could you reach?",
                )
            )
            out = []
            for name, title in [
                ("fire", "You fired"),
                ("incoming", "You took damage"),
                ("outgoing", "You dealt damage"),
                ("answer", "You hit the killer"),
                ("wait", "You traded"),
                ("selfdeath", "You died"),
            ]:
                if t[name][a] != 999:
                    out.append((t[name][a], f"{title} +{t[name][a]} ticks"))
            result = [v for _, v in sorted(out)]
            if not t["risk"][a]:
                result.append("You survived the window")
            if z["remaining"][s] < age - since + 128:
                result.append("Round ended early")
            result.append("T won" if entry.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(result)))
            if good[a] not in shown or a in (13352, 2948, 18807, 18993):
                shown.add(good[a])
                print(
                    a,
                    mode,
                    cases[-1]["match"],
                    cases[-1]["meta"],
                    cases[-1]["play"],
                    ranking,
                    cases[-1]["cues"],
                    answers[-1]["desc"],
                )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "beechdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "beech.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
