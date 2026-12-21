"""Review the injured player's view with five possible outcomes.

No opponent positions, names, paths or identities are exported.
All positions and pulses shown precede or coincide with the pause.
Forecast recalculation is limited to a single eight-tick advance.
Use the first threshold crossing per round, separately by list.
"""

import json

import numpy as np
import pandas as pd
from arborscore16 import pick
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from refugegrid16 import read
from tarndeck16 import role
from wakedeck16 import MODES as OLD
from wakedeck16 import page as shell
from zephyrview16 import AGES

MODES = ["Untraded · 65%", "Delayed loss · 20%", "Traded · 25%", "Survive · 85%"]


def pct(v):
    return "<1%" if v < 0.01 else ">99%" if v > 0.99 else f"{v:.0%}"


def page():
    s = shell().replace("pct=v=>(100*v).toFixed(1)+'%'", "pct=v=>v<.001?'<0.1%':v>.999?'>99.9%':(100*v).toFixed(1)+'%'")
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    s = s.replace("After the hit", "Can your team answer?").replace("Around impact", "Friendly movement")
    s = s.replace(
        "['−1s','−0.5s','−0.125s','Impact','+'+c.age+'s'][f]",
        "(c.age?['−1s','−0.5s','−0.125s','Impact','+'+c.age+'s']:['−1s','−0.5s','−0.25s','−0.125s','Impact'])[f]",
    )
    s = s.replace(
        "</section>",
        """</section><article>
<style>
#tree{display:grid;gap:.55rem;margin-top:1rem;font-size:.93rem;font-variant-numeric:tabular-nums}
#tree div{display:grid;grid-template-columns:minmax(9em,1fr) minmax(2rem,2fr) 3.8em;align-items:center;gap:7px}
#tree i{display:block;width:100%;height:10px;border-radius:2px;background:#344a53}
#tree b{display:block;height:100%;border-radius:2px}
#tree span{text-align:right}
#tree .actual{outline:1px solid #b7e9d6;outline-offset:2px}
@media(max-width:420px){#tree{font-size:.8rem}}
</style><strong>How the next two seconds could unfold</strong>
<div id="tree"></div><p>Early means within half a second. Late means after that, through two seconds.
A trade can follow for another two seconds from the loss. Reveal outlines the observed branch.</p></article>""",
    )
    s = (
        s[: s.index(" el('question').textContent")]
        + """
 el('question').textContent='How much cover do you have?';
 el('path').textContent=c.state;
 el('estimate').textContent=pct(c.p)+' '+['you die without a trade','you die after ½ s but within 2 s',
 'you die and a teammate trades','you survive the window'][c.mode];
 const names=['Survive','Early · untraded','Late · untraded','Early · traded','Late · traded'];
 el('tree').innerHTML=c.law.map((v,j)=>'<div>'+names[j]+'<i><b style="width:'+(v*100)+'%;background:'+
 ['#79d7bb','#ffa57e','#ffa57e','#9ccaf8','#9ccaf8'][j]+'"></b></i><span>'+pct(v).replace('<','&lt;')+'</span></div>').join('');
"""
        + s[s.index(" el('base').textContent") :]
    )
    s = s.replace(
        "el('result').textContent=answers[list[at]].desc",
        """const a=answers[list[at]];
 el('result').textContent=a.desc;el('tree').children[a.branch].classList.add('actual')""",
    )
    s = (
        s[: s.index("<p>Start with an ally")]
        + """
<p>You took gun damage and are still alive. You had possible screen contact at this pause
or within the previous half second. A teammate stayed quiet since before the hit and has yet
to take gun damage since. Review the ally with a clear, well-aligned angle to your last possible
contact if one qualifies, otherwise the nearest eligible quiet ally. Both trails end at the pause.
Walls and elevation are omitted. Your aim at the pause points up.</p>
<p>Gold marks estimate nearby steps in the last half second. Missing reports can resemble silence.
The estimates assume shared friendly information. Static map lines to a remembered position
do not establish a clear shot. Hearing, attention, intent and enemy movement are unknown.</p>
<p>Look ahead up to two seconds or round end. A trade requires a different surviving teammate to kill
your killer within two seconds after your death. Each list takes its first call per round and lists
can overlap. Advance moves the forecast by ⅛ second when still eligible. For survival the
reported lead is time to the end of observation. Use for replay review.</p></main>
"""
        + s[s.index("<script>") :]
    )
    assert "c.law" in s and all(a in s for a in MODES)
    return s


def main():
    d = development()[0]
    with np.load(OUT / "birchview-local.npz") as f:
        t = dict(f)
    with np.load(OUT / "birchlife-local.npz") as f:
        np.testing.assert_array_equal(t["q"], f["q"])
        pred = f["full"]
    z = read()
    r, e, j, age = t["r"], t["e"], t["j"], t["age"]
    mate = np.where(t["watch_slot"] >= 0, t["watch_slot"], t["i"])
    assert ((j != mate) & (j // 5 == mate // 5)).all()
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        k = np.searchsorted(f["ep"], e)
        np.testing.assert_array_equal(f["ep"][k], e)
        bits = f["sound"][k[:, None], j[:, None], 0, AGES.searchsorted(age)[:, None] - 2 + np.arange(4)]
    np.testing.assert_array_equal(bits.sum(1), t["step32_j"])
    np.testing.assert_allclose(pred[:, :5].sum(1), 1.0)
    branch = np.where(t["lost"], 1 + t["late"].astype(int) + 2 * t["trade"].astype(int), 0)
    rows, cases, answers = [], [], []
    index = np.full((max(e) + 1, 10), -1)
    index[e, age // 8] = np.arange(len(e))
    nxt = index[e, age // 8 + 1]
    for mode, (col, cut, good) in enumerate(
        [(9, 0.65, t["unpaid"]), (7, 0.20, t["late"]), (8, 0.25, t["trade"]), (0, 0.85, ~t["lost"])]
    ):
        p = pred[:, col]
        ids = pick(t, p >= cut, p)
        x = ids[good[ids]]
        lead = t["jdeath"][x] if col else np.minimum(128, z["remaining"][e[x]] - age[x])
        assert (lead >= 0).all() and (lead <= 128).all()
        lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(r)),
                n=len(ids),
                hits=len(x),
                false=len(ids) - len(x),
                forecast=float(p[ids].mean()),
                rate=len(x) / len(ids),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(lead) / 64),
                one=int((lead >= 64).sum()),
                half=int((lead > 32).sum()),
                early=int(t["early"][ids].sum()),
                trades=int(t["trade"][ids].sum()),
                end=int((~t["full"][ids]).sum()),
                advances=int((nxt[ids] >= 0).sum()),
                wins=int(t["win"][ids].sum()),
            )
        )
        shown = set()
        for a in ids[np.argsort(-p[ids], kind="stable")]:
            s = e[a]
            who = j[a]
            ally = mate[a]
            match = d.iloc[r[a]]
            ticks = [-64, -32, -8, 0, age[a]] if age[a] else [-64, -32, -16, -8, 0]
            ix = np.searchsorted(z["off"], ticks)
            np.testing.assert_array_equal(z["off"][ix], ticks)
            h = z["x"][s, ix].copy()[None]
            traj, gap, diff = trails(h, 0, who, ally)
            health = int(h[0, 4, ally, 5])
            assert health > 0
            state = (
                "You may be flashed."
                if t["flash"][a]
                else ("Your item looks loaded." if t["ready"][a] else "Check your item, ammo and reload.")
            )
            if t["watch_slot"][a] >= 0:
                prompt = f"{role(ally)} aims within 10° of your last possible contact. Could you wait for support?"
            else:
                prompt = f"{role(ally)} is the closest quiet helper. Could they cover the same angle?"
            seconds = (t["clock"][a] - z["start"][s]) / 64
            position = (
                "Wall rays to the last observed position look blocked."
                if t["cover"][a]
                else "At least one map ray to the last observed position looks open."
            )
            cases.append(
                dict(
                    mode=mode,
                    law=pred[a, :5].round(10).tolist(),
                    match=" vs ".join(x.upper() for x in match.pair.split("|")),
                    meta=f"{match['map'].title()} · Round {match['round']} · {seconds:.2f}s after freeze",
                    play=f"You’re {role(who)} with {t['hp'][a]:.0f} HP. You took a hit {age[a] / 64:g}s ago.",
                    state=state,
                    health=health,
                    p=float(p[a]),
                    cues=bits[a].astype(int).tolist(),
                    trails=traj,
                    gap=gap,
                    diff=diff,
                    ally=role(ally),
                    prompt=prompt,
                    live=True,
                    age=age[a] / 64,
                    note=f"You turned {t['turn'][a]:.0f}° in the last ⅛ s. {position}",
                )
            )
            out = ["Matched" if good[a] else "Miss"]
            if t["lost"][a]:
                out.append(f"You died +{t['jdeath'][a]} ticks")
                out.append(f"Traded {t['trade_ticks'][a]} ticks later" if t["trade"][a] else "No qualifying trade")
            else:
                out.append("Survived through the window")
            if not t["full"][a]:
                out.append("Window shortened by round end")
            out.append("T won" if match.win else "CT won")
            b = nxt[a]
            update = "No next eligible estimate."
            if b >= 0:
                assert age[b] == age[a] + 8 and j[b] == j[a]
                update = (
                    f"After another ⅛ s, {t['hp'][b]:.0f} HP. Chance of dying without a trade "
                    f"went from {pct(pred[a, 9])} to {pct(pred[b, 9])}. Chance of surviving is now {pct(pred[b, 0])}."
                )
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out), update=update, branch=int(branch[a])))
            if good[a] not in shown:
                shown.add(good[a])
                print(a, mode, cases[-1]["match"], cases[-1]["meta"], role(who), role(ally), p[a], prompt, answers[-1])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "birchdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "birch.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
