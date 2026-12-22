"""Petalite. Review exposure and teammate replies in development replays."""

import json

import numpy as np
from petalitecalls16 import OUT, calls

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Petalite · Who can answer the first hit?</title><style>
*{box-sizing:border-box}body{background:#101922;color:#eaf2f5;font:16px/1.5 system-ui;
margin:auto;padding:18px;max-width:800px}
nav,.row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
b,strong{color:#f8ce70}h1{font-size:clamp(23px,4vw,36px);line-height:1.2;margin:16px 0}p{color:#bed0d8}
section{background:#172635;border:1px solid #314658;border-radius:16px;padding:16px;margin:16px 0}
button,select{font:inherit;background:#22384b;border:1px solid #50718a;border-radius:9px;color:inherit;
max-width:100%;padding:9px;cursor:pointer}#show{color:#101922;background:#f8ce70;font-weight:700}
small,summary{color:#abc5d0}.row{border-top:1px solid #32485b;padding:10px 0}
.row small{flex:1 1 230px}.bar{height:5px;background:#30475c;flex:1 1 100%;border-radius:5px}
.bar i{background:#65d4bd;height:100%;display:block;border-radius:5px}#answer{color:#fff0c6}
</style>

<strong>CHIMERA 16 · SPECTATOR REVIEW</strong>
<p>Who can answer the first hit? Pick a player before the plant and review what happened next.</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p>
<div id=bins></div><p id=team></p><small id=odds></small>
<label>Compare <select id=metric>
<option value=5>Unanswered · observer</option><option value=6>Unanswered · team</option>
<option value=7>Any incoming hit</option><option value=8>Any reply</option>
<option value=3>Equipment</option><option value=2>Health</option></select></label>
<p id=legend></p>
<div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>Scoring the call</summary>
<p>Focus is the site with higher combined T proximity at this pause.
Left and right refer to radar positions. On Nuke the zones are upper and lower.
Each player with a live ally has five seconds to take a first gun hit.
Unanswered means that hit arrives at +1 to +5 seconds and no ally damages
the same attacker by gun within the next 1.5 seconds. Earlier hits count
against this prediction. A named reply requires the first such ally.
Quick replies must come within half a second. Team uses anonymous estimated cues
and friendly telemetry. All cases here are spectator reviews.</p>
<p>First call in each list per round. Each slot number starts at 1 within the team.
Pulses mean reported shots or steps by that player in the past half second. The model uses
hidden positions. It cannot tell what anyone heard or saw.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['Observer · 40%','Team · 38%','Reply · 15%','Quick reply · 9%']
data.forEach((g,i)=>el('mode').add(new Option(titles[i],i)))
function draw(){
 const c=list[at]
 el('meta').textContent=c.meta
 el('call').textContent=c.a+' · '+c.pick
 el('note').textContent=pct(c.p)+' forecast · '+c.lines
 el('team').textContent='Compare who is exposed and who can respond'
 el('odds').textContent='Both teams at the read'
 el('players').replaceChildren()
 const metric=+el('metric').value
 el('legend').textContent=metric===5?'Unanswered gun hit at 1–5 s · observer':
 metric===6?'Unanswered gun hit at 1–5 s · team':
 metric===7?'Taking a gun hit by +5 s':
 metric===8?'Taking a gun hit with a teammate replying':
 metric===3?'Equipment value · % of $10,000, capped':'Health · % of 100 HP'
 c.friends.forEach(row=>{
 const [name,flags]=row,p=row[metric]
 const div=document.createElement('div');div.className='row'
 div.innerHTML='<span></span><small></small><span></span><div class=bar><i></i></div>'
 div.children[0].textContent=name;div.children[1].textContent=flags;div.children[2].textContent=pct(p)

 div.querySelector('i').style.width=pct(p)
 if([c.a,c.b].includes(name))div.style.color='#f8ce70'
 el('players').append(div)})
 el('num').textContent=(at+1)+' / '+list.length;el('answer').textContent='';el('show').textContent='Reveal'
}
function reset(){
 el('metric').value=[5,6,8,8][+el('mode').value]
 const g=data[+el('mode').value];list=g.rows.filter(c=>!el('miss').checked||!c.ok);at=0
 el('rate').textContent='Full list · '+g.hits+' of '+g.rows.length+' correct · '+pct(g.avg)+' predicted · '
 +pct(g.hits/g.rows.length)+' observed'
 draw()
}
el('metric').onchange=draw
el('mode').onchange=el('miss').onchange=reset
el('next').onclick=()=>{at=(at+1)%list.length;draw()}
el('prev').onclick=()=>{at=(at+list.length-1)%list.length;draw()}
el('show').onclick=()=>{const c=list[at];if(el('answer').textContent){draw();return}
el('answer').textContent=(c.ok?'Correct. ':'Miss. ')+c.result;el('show').textContent='Hide'
el('players').querySelectorAll('small').forEach((node,i)=>{
 const hint=document.createElement('strong')
 hint.style.display='block'
 hint.textContent=c.friends[i][4]
 node.append(hint)
})}
reset()
</script></html>"""


def name(a):
    return ("T" if a < 5 else "CT") + str(a % 5 + 1)


def case(g, k):
    z = g["z"]
    r = g["rows"][k]
    f = z["frame"].iloc[r]
    i = g["i"][k]
    names = [name(int(h)) for h in z["order"][r]]
    site = int(z["site"][r])
    zones = ["Upper", "Lower"] if f["map"] == "nuke" else ["Left", "Right"]
    meta = f"{f['pair']} · {f['map'].title()} · R{f['round']} · Tick {z['tick'][r]}"
    roster = []
    bank = g["b"]
    q = g["a"][k]
    for h, person in enumerate(names):
        x = z["pos"][r, 2, h]
        if x[5] <= 0:
            continue
        flags = [f"{int(x[5])} HP", f"{z['main'][r, h, 3]:.0f} u to focus"]
        if z["items"][r, h, 0]:
            flags.append("C4 at trigger")
        if x[14] > 0:
            flags.append("Flash report")
        if z["pulse"][r, h, 0]:
            flags.append("Shot")
        if z["pulse"][r, h, 1]:
            flags.append("Step")
        idx = z["order"][r, h]
        label = "No unique first hit"
        lag = bank["lag"][q, idx]
        if lag <= 320:
            label = f"Hit by {name(bank['shooter'][q, idx])} +{lag / 64:.2f} s"
            if bank["delay"][q, idx] <= 96:
                other = int(bank["helper"][q, idx].argmax()) + 5 * (idx // 5)
                label += f" · {name(other)} replied +{(lag + bank['delay'][q, idx]) / 64:.2f} s"
            else:
                label += " · no reply"
            if bank["death"][q, idx] <= lag + 96:
                label += " · fell"
        if not bank["eligible"][q, idx]:
            flags.append("Solo · unscored")
        roster.append(
            [
                person,
                " · ".join(flags),
                float(x[5] / 100),
                float(min(x[7] / 10000, 1)),
                label,
                *map(float, g["odds"][k, idx]),
            ]
        )
    a = name(i)
    h = g["h"][k]
    b = name(h) if h >= 0 else ""
    result = next(person[4] for person in roster if person[0] == a)
    result += " · T won" if bank["win_t"][q] else " · CT won"
    pick = "Unanswered hit" if h < 0 else f"Reply by {b}"
    if g["key"] == "quick":
        pick += " within 0.5 s"
    lines = f"Focus {zones[site]} · {a} at risk"
    return dict(
        meta=meta,
        a=a,
        b=b,
        lines=lines,
        friends=roster,
        p=float(g["p"][k]),
        pick=pick,
        ok=bool(g["ok"][k]),
        result=result,
    )


def main():
    result = []
    for g in calls():
        rows = [case(g, k) for k in np.argsort(-g["p"])]
        for good in (True, False):
            e = next((q for q in rows if q["ok"] == good), None)
            if e is None:
                continue
            print(g["key"], good, e["meta"], e["a"], e["b"], e["pick"], round(e["p"], 3), e["result"])
        result.append(dict(rows=rows, hits=int(g["ok"].sum()), avg=float(g["p"].mean())))
    file = OUT / "dueldesk_local" / "petalite.html"
    file.parent.mkdir(exist_ok=True)
    file.write_text(
        PAGE.replace("__DATA__", json.dumps(result, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    main()
