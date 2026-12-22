"""Titanite. Review named C4 recoveries in development replays."""

import json

import numpy as np
from benitoitecross16 import pulses
from titanitecalls16 import OUT, calls

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Titanite · Who retrieves the C4?</title><style>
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
<p>Who retrieves the C4? Pick a player before the plant and review what happened next.</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p>
<div id=bins></div><p id=team></p><small id=odds></small>
<label>Compare <select id=metric>
<option value=5>Retrieves</option><option value=6>Retrieves after ≥1 s</option>
<option value=7>Retrieves and survives</option><option value=8>Retrieves and team plants</option>
<option value=9>Retrieves and team gains</option><option value=10>Retrieves and team wins</option>
<option value=3>Equipment</option><option value=2>Health</option></select></label>
<p id=legend></p>
<div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>Scoring the call</summary>
<p>The first reported pickup by a T within five seconds counts. Survival means the named player
lives through the five-second mark or earlier round end. A gain means CT lost more players
than T during this interval. The team can plant later with another carrier, or win without a plant.
The estimated C4 location is where its owner released it. An item may move.</p>
<p>First eligible call per round in each list. The clock starts half a second after a gun death.
Only T slots can retrieve the bomb. Pulse labels cover half a second. Both teams' positions
are visible here. Spectator review only. Actual perception and intent are unknown.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['Retrieves ≥50%','Delayed pickup ≥35%','Survives ≥45%',
'Team plants ≥30%','Team gains ≥18%','Team wins ≥25%']
data.forEach((g,i)=>el('mode').add(new Option(titles[i],i)))
function draw(){
 const c=list[at]
 el('meta').textContent=c.meta
 el('call').textContent=c.a+' · '+c.pick
 el('note').textContent=pct(c.p)+' forecast · '+c.lines
 el('bins').textContent='Pickup by any T · '+pct(c.total)
 el('team').textContent='Round win forecast · T '+pct(c.price)
 el('odds').textContent='Every forecast below requires a pickup by the named player.'
 el('players').replaceChildren()
 const metric=+el('metric').value
 el('legend').textContent=metric>=5?el('metric').selectedOptions[0].textContent:
 metric===3?'Equipment value · % of $10,000, capped':'Health · % of 100 HP'
 c.friends.forEach(row=>{
 const [name,flags]=row,p=row[metric]
 const div=document.createElement('div');div.className='row'
 div.innerHTML='<span></span><small></small><span></span><div class=bar><i></i></div>'
 div.children[0].textContent=name;div.children[1].textContent=flags;div.children[2].textContent=metric>=5&&name.startsWith("CT")?"—":pct(p)

 div.querySelector('i').style.width=pct(p)
 if([c.a,c.b].includes(name))div.style.color='#f8ce70'
 el('players').append(div)})
 el('num').textContent=(at+1)+' / '+list.length;el('answer').textContent='';el('show').textContent='Reveal'
}
function reset(){
 el('metric').value=[5,6,7,8,9,10][+el('mode').value]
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
    h = o["h"][j]
    f = z["frame"].iloc[r]
    meta = f"{f['pair']} · {f['map'].title()} · R{f['round']} · Tick {o['t'][j]}"
    roster = []
    odds = g["odds"][j]
    for a in range(10):
        if not o["live"][j, a]:
            continue
        x = o["pose"][j, 2, a]
        marker = o["home"][j]
        dist = np.linalg.norm(marker - x[:3])
        prev = np.linalg.norm(marker - o["pose"][j, 0, a, :3])
        flags = [f"{x[5]:.0f} HP", f"{dist:.0f} u to release", f"{prev - dist:+.0f} u closer"]
        slot = np.flatnonzero(z["order"][r] == a).item()
        if z["pulse"][r, slot, 0]:
            flags.append("Shot")
        if z["pulse"][r, slot, 1]:
            flags.append("Step")
        if x[14] > 0:
            flags.append("Flash")
        hints = []
        if a < 5 and o["y"][j, a, 0]:
            hints.append("Retrieved")
        if o["aux"][j, a, 0]:
            hints.append("Closed ≥120 u")
        if b["a"][h] == a:
            hints.append("First kill")
        if b["reply"][h] == a:
            hints.append("Traded killer")
        if b["d"][h, a] <= 320:
            hints.append(f"Fell +{b['d'][h, a] / 64:.2f} s")
        else:
            hints.append("Survived")
        probs = odds[a, :6] if a < 5 else np.zeros(6)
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
    who = o["y"][j, :, 0]
    result = "No pickup in five seconds"
    if who.any():
        result = f"{name(who.argmax())} picked up at +{o['wait'][j] / 64:.2f} s"
    if b["a"][h] < 10:
        result += f" · {name(b['a'][h])} killed {name(b['v'][h])} at +{b['lag'][h] / 64:.2f} s"
        if b["reply"][h] < 10:
            result += f" · {name(b['reply'][h])} traded at +{b['fall'][h] / 64:.2f} s"
    result += f" · T net {b['gap'][h]:+d}"
    result += " · Planted" if o["plant"][j] else " · No plant"
    result += " · T won" if o["win"][j] else " · CT won"
    verb = dict(
        who="Retrieves the C4",
        late="Retrieves after ≥1 s",
        survive="Retrieves and survives",
        plant="Retrieves and team plants",
        ahead="Retrieves and team gains",
        win="Retrieves and team wins",
    )
    return dict(
        meta=meta,
        a=name(i),
        b="",
        lines=f"Within 5 s · release {o['age'][j]:.2f} s ago",
        friends=roster,
        p=float(g["p"][k]),
        pick=verb[g["key"]],
        ok=bool(g["ok"][k]),
        result=result,
        total=float(odds[:, 0].sum()),
        price=float(odds[0, 12]),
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
    file = OUT / "dueldesk_local" / "titanite.html"
    file.parent.mkdir(exist_ok=True)
    file.write_text(
        PAGE.replace("__DATA__", json.dumps(result, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    main()
