"""Forecast a 125 ms response window after a teammate has been hit.

Historical friendly traces, anonymous pulses and shared status only.
Later predictions and realized outcomes remain hidden until requested.
Times are relative to the pause except for the marked injury itself.
"""

import json

import numpy as np
import pandas as pd
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from refugegrid16 import read
from tarndeck16 import role
from wakedeck16 import page as shell
from wakeview16 import take
from yarnview16 import AGES, labels

MODES = ["Best window · 30%", "Next ⅛ s · 40%", "⅛ to ½ s · 30%", "½ to 2 s · 30%", "Hit back · 30%"]


def page():
    s = shell()
    options = "".join(f'<option value="{i}">{name}</option>' for i, name in enumerate(MODES))
    s = s[: s.index("<option")] + options + s[s.index("</select>") :]
    s = s.replace("After the hit", "The first shot").replace("Around impact", "Friendly movement")
    s = s.replace(
        "['−1s','−0.5s','−0.125s','Impact','+'+c.age+'s'][f]",
        "(c.age?['−1s','−0.5s','−0.125s','Impact','+'+c.age+'s']:['−1s','−0.5s','−0.25s','−0.125s','Impact'])[f]",
    )
    s = s.replace(
        "</section>",
        """</section>
<style>
#bars{height:92px;display:grid;grid-template-columns:repeat(16,minmax(0,1fr));gap:3px;
margin:1rem 0 .4rem;align-items:end;border-bottom:1px solid #53727e}
#bars button{padding:0;border-radius:3px 3px 0 0;border:none;background:#80cbb7;min-height:4px;
min-width:0;width:100%;transition:none}
#bars button.peak{background:#efba73}
#bars button:hover,#bars button:focus-visible{outline:2px solid white}
#bars button.actual{outline:2px solid #fff;box-shadow:0 -4px 0 #fff}
#scale{display:flex;justify-content:space-between;color:#abc7d5;font-size:.84rem}
#readbar{min-height:1.8rem;margin-top:.6rem;font-variant-numeric:tabular-nums}
</style>
<article><strong>When will you shoot?</strong>
<div id="bars" aria-label="Shot probabilities in 125 millisecond windows"></div>
<div id="scale"><span>Now</span><span>0.5 s</span><span>1 s</span><span>1.5 s</span><span>2 s</span></div>
<div id="readbar" aria-live="polite"></div><small id="noFire"></small></article>""",
    )
    s = (
        s[: s.index(" el('question').textContent")]
        + """
 el('question').textContent='How much time do you have to respond?';
 el('path').textContent=c.state;
 el('estimate').textContent=pct(c.p)+' '+['first shot at '+windowLabel(c.peak),
 'first shot in the next ⅛ s','first shot after ⅛ s and by ½ s',
 'first shot after ½ s and by 2 s','you hit the attacker before taking gun damage'][c.mode];
 const bars=el('bars');bars.replaceChildren();
 const peak=Math.max(...c.dist,0.01);
 for(let i=0;i<16;i++){
  const btn=document.createElement('button'),label=windowLabel(i)+' · '+pct(c.dist[i]);
  btn.title=label;btn.setAttribute('aria-label',label);btn.style.height=(92*c.dist[i]/peak)+'px';
  if(i===c.peak)btn.className='peak';
  btn.onmouseenter=btn.onfocus=btn.onclick=()=>{el('readbar').textContent=label};
  bars.appendChild(btn)
 }
 el('readbar').textContent='Peak at '+windowLabel(c.peak)+' · '+pct(c.dist[c.peak]);
 el('noFire').textContent=pct(c.none)+' chance of no qualifying shot';
"""
        + s[s.index(" el('base').textContent") :]
    )
    s = s.replace(
        "function draw()",
        """function windowLabel(i){return (1+8*i)+'–'+(8+8*i)+' ticks'}
function draw()""",
    )
    s = s.replace(
        "el('result').textContent=answers[list[at]].desc",
        """
const a=answers[list[at]];el('result').textContent=a.desc;
if(a.bin>=0)el('bars').children[a.bin].classList.add('actual')""",
    )
    s = (
        s[: s.index("<p>Start with an ally")]
        + """
<p>Pause at a teammate’s injury or every eighth of a second up to one second later.
You were quiet through the injury and have yet to fire, take gun damage or die since.
Only friendly paths are shown. A downed teammate’s marker stays at impact.
Gold step marks estimate possible sounds, with gaps when reports are missing.
The estimates assume shared team information. We cannot verify hearing or vision.</p>
<p>Forecast your first shot at any target before taking gun damage or dying.
Hit back requires you to damage the initial attacker with a gun before taking gun damage or dying.
Ties fail strict order. The horizon is two seconds from the pause or round end.
Each list selects its first qualifying pause per round. Lists overlap.</p>
<p>Select a bar for its exact probability. Each is eight ticks at 64 ticks per second.
The tallest bar is gold and sets the scale for that example. Reveal marks the actual qualifying shot
in white. The next estimate, when available, uses a new two-second window.
A reaction can be too fast to act on. Use this for replay review.</p></main>
"""
        + s[s.index("<script>") :]
    )
    assert all(a in s for a in MODES) and "c.peak" in s and "windowLabel" in s
    return s


def reveal(t, a, ok, short):
    out = ["Matched" if ok else "Miss"]
    log = []
    age = t["age"][a]
    for key, event in [
        ("fire", "You fired"),
        ("lag", "You took gun damage"),
        ("death", "You died"),
        ("answer", "You hit the original attacker"),
        ("assist_kill", "You killed the attacker"),
        ("lost", "Ally took further gun damage"),
        ("ally_dead", "Ally died"),
    ]:
        dt = t[key][a]
        if age < dt <= age + 128:
            log.append((dt - age, event))
    for dt, event in sorted(log):
        out.append(f"{event} +{dt / 64:.2f}s ({dt} ticks)")
    if t["fire"][a] > age + 128:
        out.append("No shot from you")
    if short:
        out.append("Round shortened follow-up")
    return out


def update(t, a, nxt):
    b = nxt[a]
    if b < 0:
        return "No later eligible estimate for this player and injury."
    assert t["k"][b] == t["k"][a] and t["age"][b] == t["age"][a] + 8
    status = f"Your teammate has {t['ally_hp'][b]:.0f} HP." if t["ally_live"][b] else "Your teammate is down."
    return (
        f"After another ⅛ s you have {t['health'][b]:.0f} HP. {status} "
        f"Chance of firing in the next ⅛ s changed from {t['tick_p'][a, 0]:.0%} to {t['tick_p'][b, 0]:.0%}. "
        f"Chance of hitting back in two seconds is now {t['counter'][b]:.0%}."
    )


def main():
    d = development()[0]
    with np.load(OUT / "yarnview-local.npz") as f:
        t = dict(f)
    z = read()
    r, i, j, e = t["r"], t["i"], t["j"], t["e"]
    assert ((i != j) & (i // 5 == j // 5)).all()
    ages = np.searchsorted(AGES, t["age"])
    idx = np.full((max(t["k"]) + 1, len(AGES) + 1), -1)
    idx[t["k"], ages] = np.arange(len(e))
    nxt = idx[t["k"], ages + 1]
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        k = np.searchsorted(f["ep"], e)
        np.testing.assert_array_equal(f["ep"][k], e)
        bits = f["sound"][k[:, None], i[:, None], 0, t["age"][:, None] // 8 + np.arange(4)]
    np.testing.assert_array_equal(bits.sum(1), t["step32"])
    y = labels(t, t)
    rows, cases, answers = [], [], []
    pred = t["tick_p"]
    np.testing.assert_allclose(pred.sum(1) + t["none"], 1.0)
    np.testing.assert_allclose(pred.sum(1), t["first"])
    assert (pred >= 0).all()
    peak = pred.argmax(1)
    actual = np.where(y["first"], (t["fire"] - t["age"] - 1) // 8, -1)
    short = z["remaining"][e] < t["age"] + 128
    targets = [
        ("exact", 0.30, "fire"),
        ("instant", 0.40, "fire"),
        ("soon", 0.30, "fire"),
        ("slow", 0.30, "fire"),
        ("counter", 0.30, "answer"),
    ]
    for mode, (name, cut, key) in enumerate(targets):
        p = pred.max(1) if mode == 0 else t[name]
        good = (actual == peak) if mode == 0 else y[name]
        ids = take(t, p >= cut, p)
        x = ids[good[ids]]
        delay = t[key][x] - t["age"][x]
        assert (delay >= 1).all() and (delay <= 128).all()
        lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
        second = ids[nxt[ids] >= 0]
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(r)),
                revised=len(second),
                n=len(ids),
                hits=len(x),
                false=len(ids) - len(x),
                forecast=float(p[ids].mean()),
                rate=len(x) / len(ids),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(delay) / 64),
                one=int((delay >= 64).sum()),
                any_shot=int(y["first"][ids].sum()),
                cover=int(y["cover"][ids].sum()),
                support=int(y["support"][ids].sum()),
                counter=int(y["counter"][ids].sum()),
                short=int(short[x].sum()),
            )
        )
        for a in ids[np.argsort(-p[ids], kind="stable")]:
            s = e[a]
            match = d.iloc[r[a]]
            who, ally = i[a], j[a]
            age = t["age"][a]
            live = bool(t["ally_live"][a])
            ticks = [-64, -32, -8, 0, age] if age else [-64, -32, -16, -8, 0]
            ix = np.searchsorted(z["off"], ticks)
            np.testing.assert_array_equal(z["off"][ix], ticks)
            h = z["x"][s, ix].copy()[None]
            if not live:
                h[0, -1, ally] = h[0, 3, ally]
            traj, gap, diff = trails(h, 0, who, ally)
            assert abs(gap[3 if age else 4] - t["gap"][a]) < 0.51
            state = (
                "You may be flashed."
                if t["flash"][a]
                else ("Your gun appears ready." if t["ready"][a] else "Check your item, ammo and reload.")
            )
            prompt = "Did your view just open, or were you already holding the angle?"
            seconds = (t["clock"][a] - z["start"][s]) / 64
            turn = abs((h[0, 4, who, 3] - h[0, 3, who, 3] + 180) % 360 - 180)
            move = np.linalg.norm(h[0, 4, who, :3] - h[0, 3, who, :3])
            cases.append(
                dict(
                    mode=mode,
                    peak=int(peak[a]),
                    dist=pred[a].round(7).tolist(),
                    none=float(t["none"][a]),
                    match=" vs ".join(x.upper() for x in match.pair.split("|")),
                    meta=f"{match['map'].title()} · Round {match['round']} · {seconds:.2f}s after freeze",
                    play=f"You’re {role(who)} with {t['health'][a]:.0f} HP. {role(ally)} took a hit {age / 64:g}s ago.",
                    state=state,
                    health=int(t["ally_hp"][a]) if live else 0,
                    p=float(p[a]),
                    cues=bits[a].astype(int).tolist(),
                    trails=traj,
                    gap=gap,
                    diff=diff,
                    ally=role(ally),
                    prompt=prompt,
                    live=live,
                    age=age / 64,
                    note=f"You turned {turn:.0f}° and shifted {move:.0f} units since the previous slider frame.",
                )
            )
            out = reveal(t, a, good[a], short[a])
            out.append("T won" if match.win else "CT won")
            answers.append(dict(bin=int(actual[a]), ok=bool(good[a]), desc=" · ".join(out), update=update(t, a, nxt)))
            if a in (26000, 79942, 100818, 219091, 16469, 25732, 19640, 110302, 17249, 12699, 7487, 12548):
                print(
                    a,
                    mode,
                    cases[-1]["match"],
                    cases[-1]["meta"],
                    role(who),
                    p[a],
                    peak[a],
                    actual[a],
                    answers[-1]["desc"],
                )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "yarndeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "yarn.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
