"""Chrysoberyl. Review the next gun kill and five-second casualty margin in development replays."""

import json

import numpy as np
from chrysoberylcalls16 import OUT, calls

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Chrysoberyl · Who can answer the first kill?</title><style>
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
<p>Who can answer the first kill? Pick a player before the plant and review what happened next.</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p>
<div id=bins></div><p id=team></p><small id=odds></small>
<label>Compare <select id=metric>
<option value=5>First killer</option><option value=6>First victim</option>
<option value=7>Second killer</option><option value=8>Second victim</option>
<option value=9>Quiet second killer</option><option value=10>Quiet second victim</option>
<option value=11>Trade shooter</option>
<option value=3>Equipment</option><option value=2>Health</option></select></label>
<p id=legend></p>
<div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>Scoring the call</summary>
<p>Focus is the site with higher combined T proximity at this pause.
Left and right refer to radar positions. On Nuke the zones are upper and lower.
Name the opposing gun kills in the next five seconds. Simultaneous kills
make that place in the sequence unresolved. A quiet call requires no shot,
opposing damage or death before one full second. A sustained gain means
the other side lost more players at every tick from three through five
seconds after the pause. Ending the round freezes the counts. An answer is a second kill by the other team.
A trade here requires that answer to kill the first shooter within 1.5 seconds of the
first kill and the responder to survive the return tick. The opening shooter can
also be traded later in the sequence. Count deaths of any cause in the margin.
Line access approximates travel to an unobstructed shot at the named target's
current position. It uses static geometry and may fall back to target distance.
Smoke, doors and movement can invalidate the angle. Spectator review only.</p>
<p>First call in each list per round. Each slot number starts at 1 within the team.
Pulses mean reported shots or steps by that player in the past half second. The model uses
hidden positions. It cannot tell what anyone heard or saw.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['Second pair ≥10%','Quiet second pair ≥2%','Trade ≥4%',
'Quiet first pair ≥8%','Answer ≥6%','Quiet answer ≥1%']
data.forEach((g,i)=>el('mode').add(new Option(titles[i],i)))
function draw(){
 const c=list[at]
 el('meta').textContent=c.meta
 el('call').textContent=c.a+' · '+c.pick
 el('note').textContent=pct(c.p)+' forecast · '+c.lines
 el('bins').textContent='Sustained gain · T '+pct(c.held[0])+' · CT '+pct(c.held[1])
 +' · Neither '+pct(Math.max(0,1-c.held[0]-c.held[1]))
 el('team').textContent='Who figures in each exchange?'
 el('odds').textContent='These probabilities include all possible pairings and the chance of no kill.'
 el('players').replaceChildren()
 const metric=+el('metric').value
 el('legend').textContent=metric===5?'First shooter':
 metric===6?'First victim':
 metric===7?'Second shooter':
 metric===8?'Second victim':
 metric===9?'Second shooter after a quiet second':
 metric===10?'Second victim after a quiet second':
 metric===11?'Answers by trading the first shooter':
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
 el('metric').value=[7,9,11,5,7,9][+el('mode').value]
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
    flow = g["flow"]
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
        label = "Outside the first pair"
        if bank["tie"][q]:
            label = "Multiple victims"
        elif bank["a"][q] >= 10:
            label = "No opposing gun kill"
        elif bank["a"][q] == idx:
            label = "Killer"
        elif bank["v"][q] == idx:
            label = "Victim"
        elif bank["reply"][q] == idx:
            label = "Traded the killer"
        if flow["who"][q] == idx:
            label += " · took second kill"
        if flow["gone"][q] == idx:
            label += " · second victim"
        death = bank["d"][q, idx]
        if death <= 320:
            label += f" · fell +{death / 64:.2f} s"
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
    shooter = bank["a"][q]
    result = "Multiple first victims" if bank["tie"][q] else "No opposing gun kill"
    if shooter < 10:
        lag = bank["lag"][q]
        result = f"{name(shooter)} killed {name(bank['v'][q])} at +{lag / 64:.2f} s"
        if bank["reply"][q] < 10:
            result += f" · {name(bank['reply'][q])} traded at +{bank['fall'][q] / 64:.2f} s"
        elif bank["fall"][q] <= lag + 96:
            result += " · killer fell without a qualifying trade"
        else:
            result += " · killer survived the window"
        if flow["who"][q] < 10:
            result += (
                f" · Second kill by {name(flow['who'][q])} on {name(flow['gone'][q])} at +{flow['lag'][q] / 64:.2f} s"
            )
        else:
            result += " · Second kill unresolved" if flow["tie"][q] else " · No second kill"
    casualties = (bank["d"][q] <= 320).reshape(2, 5).sum(1)
    result += f" · T lost {casualties[0]}, CT lost {casualties[1]}"
    if bank["action"][q] <= 320:
        result += f" · first action +{bank['action'][q] / 64:.2f} s"
    result += " · T won" if bank["win_t"][q] else " · CT won"
    result += " · Sustained gain for " + ("T" if g["held"][q, 0] else "CT" if g["held"][q, 1] else "neither side")
    verb = dict(
        second="Takes second kill on",
        quiet="Takes second kill on",
        trade="Trades out",
        delayed="Opens on",
        answer="Answers against",
        respond="Answers against",
    )
    pick = f"{verb[g['key']]} {b}"
    if g["key"] in ("quiet", "delayed", "respond"):
        pick += " after a quiet second"
    lines = f"Within 5 s · line access ≈ {g['reach'][q, i, h]:.0f} u · focus {zones[site]}"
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
        held=g["value"][q, 4:6].tolist(),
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
    file = OUT / "dueldesk_local" / "chrysoberyl.html"
    file.parent.mkdir(exist_ok=True)
    file.write_text(
        PAGE.replace("__DATA__", json.dumps(result, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    main()
