"""Scheelite. Review the race to first damage in development replays."""

import json

import numpy as np
from scheelitecalls16 import OUT, calls

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Scheelite · Who gets hit first?</title><style>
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
<p>Who gets hit first? Pick a player before the plant and review what happened next.</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p>
<div id=bins></div><p id=team></p><small id=odds></small>
<label>Compare <select id=metric>
<option value=5>Player hit first</option><option value=6>Player strikes first</option>
<option value=7>Safe after ally hit</option><option value=8>Safe after late ally hit</option>
<option value=3>Equipment</option><option value=2>Health</option></select></label>
<p id=legend></p>
<div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>Scoring the call</summary>
<p>Focus is the site with higher combined T proximity at this pause.
Left and right refer to radar positions. On Nuke the zones are upper and lower.
Each living player races their nearest rival at the pause. Which of the two
takes gun damage first over five seconds? A teammate can hit that rival first.
A safe call also needs the selected player to stay alive without opposing gun damage
through another 1.5 seconds or round end. Late requires the first hit at +1 to +5 s.
Facing requires a projected clear line within 30 degrees of the ready rival’s aim.
The rival can be behind a wall. A safe call alone cannot show anyone protected a teammate.</p>
<p>First call in each list per round. Each slot number starts at 1 within the team.
Pulses mean reported shots or steps by that player in the past half second. The model uses
hidden positions. It cannot tell what anyone heard or saw.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['Facing · safe ally hit ≥25%','Late · safe ally hit ≥30%',
'Facing · player hit ≥60%','All · safe ally hit ≥70%']
data.forEach((g,i)=>el('mode').add(new Option(titles[i],i)))
function draw(){
 const c=list[at]
 el('meta').textContent=c.meta
 el('call').textContent=c.a+' · '+c.pick
 el('note').textContent=pct(c.p)+' forecast · '+c.lines
 el('team').textContent='Compare each player with their closest rival'
 el('odds').textContent='Both teams at the read'
 el('players').replaceChildren()
 const metric=+el('metric').value
 el('legend').textContent=metric===5?'Player hit before rival':
 metric===6?'Player hits rival first':
 metric===7?'Safe after any teammate hits rival first':
 metric===8?'Safe after teammate hits rival first at 1–5 s':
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
 el('metric').value=[7,8,5,7][+el('mode').value]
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
        rival = name(bank["rival"][q, idx])
        flags.append("vs " + rival)
        if g["facing"][k, idx]:
            flags.append("Projected danger")
        label = "Same tick or unclear" if bank["tie"][q, idx] else "Neither took a gun hit"
        lag = bank["lag"][q, idx]
        if lag <= 320:
            y = bank["y"][q, idx]
            target = person if y[0] else rival
            label = f"{name(bank['src'][q, idx])} hit {target} +{lag / 64:.2f} s"
            if y[3]:
                label += f" · {person} stayed safe"
            if y[2] and not y[3]:
                label += f" · {person} took damage or fell"
            if y[6]:
                label += " · traded" if y[7] else " · lethal and untraded"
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
    rival = name(bank["rival"][q, i])
    pick = "Hit first" if h < 0 else f"Safe after {b} hits {rival}"
    if g["key"] == "late":
        pick += " at 1–5 s"
    danger = "Projected danger" if g["facing"][k, i] else "No projected danger"
    lines = f"Focus {zones[site]} · {a} vs {rival} · {danger}"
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
    file = OUT / "dueldesk_local" / "scheelite.html"
    file.parent.mkdir(exist_ok=True)
    file.write_text(
        PAGE.replace("__DATA__", json.dumps(result, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    main()
