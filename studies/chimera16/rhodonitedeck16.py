"""Rhodonite. Review two-second survival in development replays."""

import json

import numpy as np
from benitoitecross16 import pulses
from rhodonitecalls16 import OUT, calls

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Rhodonite · Who survives the next duel?</title><style>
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
<p>Who survives the next duel? Pick a player before the plant and review what happened next.</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p>
<div id=bins></div><p id=team></p><small id=odds></small>
<label>Compare <select id=metric>
<option value=5>Hits first</option><option value=6>Hit first by a rival</option>
<option value=7>Hits and survives alone</option><option value=8>Wounded and survives alone</option>
<option value=9>Both survive after this player hits</option><option value=10>Hits and both fall</option>
<option value=11>Hits and a trade follows</option><option value=12>Wounded and gets help</option>
<option value=13>Hits after ≥1 s</option>
<option value=3>Equipment</option><option value=2>Health</option></select></label>
<p id=legend></p>
<div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>Scoring the call</summary>
<p>The first unique gun HP exchange in the next three seconds selects two players.
Measure survival two seconds after that hit or through earlier round end.
Either player can die to someone else. A trade requires the killer falling to a different teammate
of the victim within 1.5 seconds and inside this horizon. Help means the next gun damage
to either player comes from the wounded player's teammate. No extra damage counts as no help.
The pair forecast includes the chance of no unique exchange.</p>
<p>Each list keeps the first qualifying alert per round. Pulses cover the last half second.
Spectator information only. These estimates cannot establish perception or intent.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['First pair ≥40%','Only hitter lives ≥30%','Only injured lives ≥8%',
'Both live ≥6%','Trade ≥6%','Help ≥3%','Delayed hit ≥10%']
data.forEach((g,i)=>el('mode').add(new Option(titles[i],i)))
function draw(){
 const c=list[at]
 el('meta').textContent=c.meta
 el('call').textContent=c.a+' · '+c.pick
 el('note').textContent=pct(c.p)+' forecast · '+c.lines
 el('bins').textContent='Given this pair · Both live '+pct(c.law[0])+' · Only hitter '+pct(c.law[1])
 +' · Only injured '+pct(c.law[2])+' · Neither '+pct(c.law[3])
 el('team').textContent='First pair · '+pct(c.total)+' sequence · '+pct(c.direct)+' direct'
 el('odds').textContent='Player rows sum across all possible opponents.'
 el('players').replaceChildren()
 const metric=+el('metric').value
 el('legend').textContent=metric>=5?el('metric').selectedOptions[0].textContent:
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
 el('metric').value=[5,7,8,9,11,12,13][+el('mode').value]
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
    j = g["rows"][k]
    r = o["u"][j]
    edge = g["edge"][k]
    i = edge // 5
    v = edge % 5 + 5 * (i < 5)
    f = z["frame"].iloc[r]
    meta = f"{f['pair']} · {f['map'].title()} · R{f['round']} · Tick {o['t'][j]}"
    roster = []
    odds = g["odds"][j]
    mode = g["mode"][j]
    late = g["late"][j]
    for a in range(10):
        if not o["live"][j, a]:
            continue
        slot = z["order"][r, a]
        x = z["pos"][r, 2, slot]
        flags = [f"{x[5]:.0f} HP"]
        if z["pulse"][r, slot, 0]:
            flags.append("Shot")
        if z["pulse"][r, slot, 1]:
            flags.append("Step")
        if x[14] > 0:
            flags.append("Flash")
        hints = []
        if o["ok"][j]:
            if o["a"][j] == a:
                hints.append("Hit first")
            if o["v"][j] == a:
                hints.append("Wounded")
            if o["helper"][j] == a:
                hints.append("Hit next")
        if b["d"][j, a] <= 320:
            hints.append(f"Fell +{b['d'][j, a] / 64:.2f} s")
        else:
            hints.append("Survived to 5 s or end")
        hit = np.arange(5) + 5 * a
        recv = o["reverse"][hit]
        probs = [
            odds[hit].sum(),
            odds[recv].sum(),
            odds[hit, 1].sum(),
            odds[recv, 2].sum(),
            odds[hit, 0].sum(),
            odds[hit, 3].sum(),
            mode[hit, 6].sum(),
            mode[recv, 4].sum(),
            late[hit].sum(),
        ]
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
    result = "No unique hit in three seconds"
    if o["ok"][j]:
        src, dst = o["a"][j], o["v"][j]
        result = f"{name(src)} hit {name(dst)} at +{o['first'][j] / 64:.2f} s"
        if o["helper"][j] < 10:
            result += f" · {name(o['helper'][j])} hit next at +{o['lag'][j] / 64:.2f} s"
        if o["step"][j] == 0:
            result += " · Immediate kill"
        result += " · " + ["Both survived", "Only hitter survived", "Only injured survived", "Both died"][o["state"][j]]
        if o["trade"][j]:
            result += " · Traded"
    result += f" · T net {b['gap'][j]:+d} at 5 s"
    result += " · T won" if o["win"][j] else " · CT won"
    verb = dict(
        pair="First pair",
        strike="Only hitter survives",
        reverse="Only injured survives",
        both="Both survive",
        trade="Trade follows",
        help="Help for injured player",
        late="Hit after ≥1 s",
    )
    q = odds[edge]
    return dict(
        meta=meta,
        a=name(i),
        b=name(v),
        lines="First gun hit within 3 s",
        friends=roster,
        p=float(g["p"][k]),
        pick=f"hits {name(v)} · " + verb[g["key"]],
        ok=bool(g["ok"][k]),
        result=result,
        total=float(q.sum()),
        law=(q / q.sum()).tolist(),
        direct=float(g["direct"][j, edge].sum()),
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
    file = OUT / "dueldesk_local" / "rhodonite.html"
    file.parent.mkdir(exist_ok=True)
    file.write_text(
        PAGE.replace("__DATA__", json.dumps(result, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    main()
