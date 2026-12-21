"""Offline spectator review of direct first alerts, with player context.

Select at fixed raw thresholds. Calibration applies to these lists alone.
Display the separate baymix estimate for each participant. Reveal actual
counts, first two gun kills with timing and outcome only on demand.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from commitjoint16 import data
from firstrike16 import I, J
from history16 import OUT, development
from tideroster16 import STACK
from tidezone16 import labels
from volleygrid16 import read


def side(j):
    return ("T" if j < 5 else "CT") + str(1 + j % 5)


def main():
    d = development()[0]
    g, t = data()
    r = g["r"]
    area, now, _ = labels(g, t)
    v = read()
    np.testing.assert_array_equal(r, v["r"])
    with np.load(OUT / "covecall-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"])
        prob, flag, cuts = z["prob"], z["alert"], z["cuts"]
    with np.load(OUT / "baymix-strict-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"])
        individual = z["player"]
    count = area.reshape(-1, 2, 5).sum(2)
    win = STACK[count @ [6, 1]]
    assert not (flag.any(1) & STACK[now.reshape(-1, 2, 5).sum(2) @ [6, 1]]).any()
    cards = []
    answers = []
    rows = []
    signal = g["signals"][:, 1]
    names = ["step in range", "opposing fire", "possible sight", "own step", "fired", "HP fell"]
    for mode, cut in enumerate(cuts):
        ids = np.flatnonzero(flag[:, mode])
        seen = t["after"][ids] >= 0
        trade = (v["l"][ids] >= 0) & (I[v["k"][ids]] == J[v["l"][ids]]) & (v["time"][ids] > v["lead"][ids])
        rows.append(
            dict(
                task="alert",
                cut=cut,
                n=len(ids),
                hits=win[ids].sum(),
                false=(~win[ids]).sum(),
                forecast=prob[ids, mode].mean(),
                actual=win[ids].mean(),
                absent=(~seen).sum(),
                opposed=(seen & (count[ids, 1] > 0)).sum(),
                few=(seen & (count[ids, 1] == 0) & (count[ids, 0] < 2)).sum(),
                first=(v["k"][ids] >= 0).sum(),
                traded=trade.sum(),
            )
        )
        slots = np.arange(10)
        for k in ids[np.argsort(-prob[ids, mode], kind="stable")]:
            f = d.iloc[r[k]]
            vals = []
            for j in slots:
                if not g["live"][k, j]:
                    vals.append(None)
                    continue
                recent = ", ".join(text for value, text in zip(signal[k, j], names, strict=True) if value > 0)
                near = "inside" if now[k, j] else "outside"
                move = round(250 * g["step"][k, 0, -1, j])
                change = "closer" if move > 0 else "farther"
                drift = "steady" if abs(move) < 10 else f"{abs(move)} units {change}"
                bomb = " · carrying C4" if g["carrier"][k, j] else ""
                vals.append(
                    [float(individual[k, j]), f"{side(j)} · {near}{bomb} · {drift} · {recent or 'no listed cue'}"]
                )
            cards.append(
                dict(
                    mode=mode,
                    match=" vs ".join(z.upper() for z in f.pair.split("|")),
                    meta=f"{f['map'].title()} · Round {f['round']} · {int(g['clock'][k])}s after freeze"
                    f" · Region {int(t['site'][k]) + 1}",
                    slots=vals,
                    prob=float(prob[k, mode]),
                )
            )
            recap = [f"{count[k, 0]} T and {count[k, 1]} CT nearby" if t["after"][k] >= 0 else "No sampled endpoint"]
            for name, key in [("k", "lead"), ("l", "time")]:
                a = v[name][k]
                if a >= 0:
                    recap.append(f"+{v[key][k] / 64:.2f}s {side(I[a])} → {side(J[a])}")
            if v["k"][k] < 0:
                recap.append("No opposing gun kill")
            if v["alt"][k] or (v["l"][k] >= 0 and v["lead"][k] == v["time"][k]):
                recap.append("Same-tick order uncertain")
            recap.append(("T" if f.win else "CT") + " won")
            answers.append(dict(ok=bool(win[k]), desc=" · ".join(recap)))
    frame = pd.DataFrame(rows)
    check = pd.read_csv(OUT / "covecall.csv").query("split=='strict' and scope=='direct_call' and model=='calibrated'")
    np.testing.assert_allclose(
        frame[["n", "hits", "false", "forecast"]], check[["n", "hits", "false_alarms", "forecast"]]
    )
    assert (frame.false == frame.absent + frame.opposed + frame.few).all()
    frame.to_csv(OUT / "covedeck.csv", index=False)
    print(frame.to_string(index=False))
    page = Path(__file__).with_name("prismcall16.html").read_text()
    head = page[: page.index("<option")].replace("Who meets whom?", "Who reaches the site?")
    nav = (
        '<option value="0">20% raw trigger</option><option value="1">40% raw trigger</option>'
        + page[page.index("</select>") : page.index('<h2 id="question"')]
    )
    body = """<h2>Will at least two Ts and no CT be nearby in five seconds?</h2>
<p id="readout"></p><section id="cards"></section><p id="step" aria-live="polite"></p>
<p>Select a slot to check the previous second. Each cell estimates a player’s
chance of being alive and nearby from a separate roster model. Route change is capped at 250 units.
Steps use estimated radius. Opposing fire can be anywhere.
Sight and sound estimates cannot establish awareness.</p>
<footer><button id="reveal">Reveal play</button><div id="result" aria-live="polite"></div></footer>
<p>Each list uses the first raw trigger per round before the formation exists. The displayed
group probability is calibrated on training alerts. Lists can overlap. Missing samples count as misses.
 Nearby means within 900 route units of the region chosen from C4 travel and T positions. Arrows
show the first two opposing firearm kills, shooter to victim.</p>
<p>Offline spectator review only. This exercise uses both teams’ positions.</p></main><script>
const [cases,answers]=__DATA__,el=id=>document.getElementById(id),pct=x=>(x*100).toFixed(1)+'%';
let at=0,list=[];
function render(){
const c=cases[list[at]];
el('count').textContent=(at+1)+' / '+list.length;el('result').textContent='';
el('meta').textContent=c.meta;el('match').textContent=c.match;
el('readout').textContent='Calibrated formation forecast · '+pct(c.prob);
function row(s,j){return '<tr><th>'+s+'</th>'+c.slots.slice(j,j+5).map((v,k)=>
'<td><button aria-label="'+s+(k+1)+'" data-i="'+(k+j)+'" '+(v?'':'disabled')+'>'+
(v?Math.round(100*v[0])+'%':'out')+'</button></td>').join('')+'</tr>'}
el('cards').innerHTML='<article><table><tr><th></th><th>1</th><th>2</th><th>3</th><th>4</th><th>5</th></tr>'+row('T',0)+row('CT',5)+'</table></article>';
const buttons=[...el('cards').querySelectorAll('button')];
buttons.forEach((b,i)=>b.onclick=()=>{buttons.forEach(x=>x.classList.toggle('active',b===x));el('step').textContent=c.slots[i][1]});
buttons[c.slots.map(x=>x?x[0]:-1).indexOf(Math.max(...c.slots.map(x=>x?x[0]:-1)))].click()
}
"""
    content = json.dumps([cards, answers], separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    tail = (
        page[page.index("function reset") : page.index("el('reveal').onclick")]
        + """el('reveal').onclick=()=>{const a=answers[list[at]];
el('result').textContent=(a.ok?'Hit · ':'Miss · ')+a.desc};
reset();</script></html>"""
    )
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "cove.html").write_text((head + nav + body + tail).replace("__DATA__", content))


if __name__ == "__main__":
    main()
