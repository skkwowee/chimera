"""Cobaltite. Review contests with a C4 carrier group in development replays."""

import json

import numpy as np
from benitoitecross16 import pulses
from cobaltitecalls16 import OUT, calls

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Cobaltite · Which CT contests the carrier group?</title><style>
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
<p>Which CT contests the carrier group? Pick a player before the plant and review what happened next.</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p>
<div id=bins></div><p id=team></p><small id=odds></small>
<label>Compare <select id=metric>
<option value=5>Contests</option><option value=6>Contests after ≥1 s</option>
<option value=7>Both quiet for ≥1 s</option><option value=8>Hits first</option>
<option value=9>Faces the carrier</option><option value=10>Kills counterpart</option>
<option value=11>Kills carrier in this duel</option><option value=12>Kills and gets traded</option>
<option value=13>Contests and survives</option><option value=14>Contests and gains</option>
<option value=15>Contests and T plants</option><option value=16>Contests and CT wins</option>
<option value=17>Contests and advances</option>
<option value=3>Equipment</option><option value=2>Health</option></select></label>
<p id=legend></p>
<div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>Scoring the call</summary>
<p>The first unique gun damage link in either direction counts. It must involve a CT and
the carrier or a T within 800 units of that carrier at this pause. The link must come within five seconds
and before plant. Quiet requires no gunfire or opposing gun HP by either participant in the first second.
A kill must be against that T in the same window. Another T has 1.5 seconds after the kill to trade.</p>
<p>Survival and casualty advantage use five seconds or round end. Plant uses 15 seconds.
Advancing requires at least 120 units of progress toward the carrier's nearer site and a 96-unit displacement
by 1.5 seconds. Pulse labels cover half a second. First call per list per round. Spectator information only.
Perception and intent remain unknown.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['Contests ≥45%','Delayed ≥20%','Both quiet ≥13%','Hits first ≥30%',
'Kills ≥25%','Survives ≥25%','Team wins ≥28%']
data.forEach((g,i)=>el('mode').add(new Option(titles[i],i)))
function draw(){
 const c=list[at]
 el('meta').textContent=c.meta
 el('call').textContent=c.a+' · '+c.pick
 el('note').textContent=pct(c.p)+' forecast · '+c.lines
 el('bins').textContent='Any contest · '+pct(c.total)
 el('team').textContent='Direct round forecast · CT '+pct(c.price)
 el('odds').textContent='Every forecast below requires the named CT to contest.'
 el('players').replaceChildren()
 const metric=+el('metric').value
 el('legend').textContent=metric>=5?el('metric').selectedOptions[0].textContent:
 metric===3?'Equipment value · % of $10,000, capped':'Health · % of 100 HP'
 c.friends.forEach(row=>{
 const [name,flags]=row,p=row[metric]
 const div=document.createElement('div');div.className='row'
 div.innerHTML='<span></span><small></small><span></span><div class=bar><i></i></div>'
 div.children[0].textContent=name;div.children[1].textContent=flags;div.children[2].textContent=metric>=5&&name.startsWith("T")?"—":pct(p)

 div.querySelector('i').style.width=pct(p)
 if([c.a,c.b].includes(name))div.style.color='#f8ce70'
 el('players').append(div)})
 el('num').textContent=(at+1)+' / '+list.length;el('answer').textContent='';el('show').textContent='Reveal'
}
function reset(){
 el('metric').value=[5,6,7,8,10,13,16][+el('mode').value]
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
    z, o, b = g["z"], g["o"], g["b"]
    i = g["i"][k]
    j = g["rows"][k]
    r = o["u"][j]
    f = z["frame"].iloc[r]
    meta = f"{f['pair']} · {f['map'].title()} · R{f['round']} · Tick {o['t'][j]}"
    roster = []
    odds = g["odds"][j]
    y = o["target"][j]
    ct = o["ct"][j]
    t = o["attack"][j]
    for a in range(10):
        if not o["live"][j, a]:
            continue
        slot = z["order"][r, a]
        x = z["pos"][r, 2, slot]
        flags = [f"{x[5]:.0f} HP"]
        if a < 5 and o["group"][j, a]:
            flags.append("Carrier" if a == o["c"][j] else "Escort")
        if z["pulse"][r, slot, 0]:
            flags.append("Shot")
        if z["pulse"][r, slot, 1]:
            flags.append("Step")
        if x[14] > 0:
            flags.append("Flash")
        hints = []
        if y[0] and a in [ct, t]:
            hints.append("Contested")
        if o["advance"][j, a]:
            hints.append("Advanced")
        if b["d"][j, a] <= 320:
            hints.append(f"Fell +{b['d'][j, a] / 64:.2f} s")
        else:
            hints.append("Survived")
        probs = odds[a - 5] if a >= 5 else np.zeros(13)
        roster.append(
            [
                name(a),
                " · ".join(flags),
                float(x[5] / 100),
                float(min(x[7] / 10000, 1)),
                " · ".join(hints),
                *map(float, probs),
            ]
        )
    result = "Tied damage links" if o["tie"][j] else "No qualifying contest"
    if y[0]:
        src, dst = (ct, t) if y[3] else (t, ct)
        result = f"{name(src)} hit {name(dst)} at +{o['lag'][j] / 64:.2f} s"
        if y[5]:
            result += f" · {name(ct)} killed {name(t)} at +{o['when'][j] / 64:.2f} s"
        if y[7]:
            result += f" · {name(o['reply'][j])} traded at +{o['fall'][j] / 64:.2f} s"
        result += f" · first personal action +{o['lead'][j] / 64:.2f} s"
    result += f" · CT net {-b['gap'][j]:+d}"
    result += " · Planted within 15 s" if o["plant"][j] else " · No plant in 15 s"
    result += " · CT won" if o["win"][j] else " · T won"
    verb = dict(
        contest="Contests",
        late="Contests after ≥1 s",
        clean="Both quiet for ≥1 s before contest",
        defend="Hits first",
        kill="Kills counterpart",
        live="Contests and survives",
        win="Contests and CT wins",
    )
    return dict(
        meta=meta,
        a=name(i),
        b="",
        lines="First contest within 5 s",
        friends=roster,
        p=float(g["p"][k]),
        pick=verb[g["key"]],
        ok=bool(g["ok"][k]),
        result=result,
        total=float(odds[:, 0].sum()),
        price=float(g["price"][j]),
    )


def main():
    result = []
    for g in calls():
        if "pulse" not in g["z"]:
            g["z"]["pulse"] = pulses(g["z"])
        rows = [case(g, k) for k in np.argsort(-g["p"])]
        for good in (True, False):
            e = next((q for q in rows if q["ok"] == good), None)
            if e is None:
                continue
            print(g["key"], good, e["meta"], e["a"], e["b"], e["pick"], round(e["p"], 3), e["result"])
        result.append(dict(rows=rows, hits=int(g["ok"].sum()), avg=float(g["p"].mean())))
    file = OUT / "dueldesk_local" / "cobaltite.html"
    file.parent.mkdir(exist_ok=True)
    file.write_text(
        PAGE.replace("__DATA__", json.dumps(result, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    main()
