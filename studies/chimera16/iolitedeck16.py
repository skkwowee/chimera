"""Iolite. Inspect gun death and trade risk across the roster in development replays."""

import json

import numpy as np
from iolitecalls16 import OUT, calls

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Iolite · Can the next kill be traded?</title><style>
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
<p>Can the next kill be traded? Forecast the next three seconds from the spectator view.</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p>
<div id=bins></div><p id=team></p><small id=odds></small>
<label>Compare <select id=metric>
<option value=5>Gun death risk</option>
<option value=3>Equipment</option><option value=2>Health</option></select></label>
<p id=legend></p>
<div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>Scoring the call</summary>
<p>Predict a gun kill in the next three seconds or before round end, whichever comes first.
For a trade, another teammate must kill the shooter with a gun within 1.5 seconds after
the victim falls and survive that tick. Replies can extend past the three seconds.
Late requires a kill at 1–3 seconds with no trade. First also requires no earlier death.
The seven marks trace the previous second, oldest on the left. ● means at least one
step, shot or opposing damage report for that player. The first mark covers 250 ms and
the rest 125 ms each. View means an estimated camera sightline to at least one enemy.
First qualifying call in each list per round.</p>
<p>Death risk includes all opposing gun killers. Each slot number starts at 1 within the team.
Pulses mean reported shots or steps by that player in the past half second. The model uses
hidden positions. It cannot tell what anyone heard or saw.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['Late untraded · 12%','First untraded at 1–3 s · 8%','Trade · 7%']
data.forEach((g,i)=>el('mode').add(new Option(titles[i],i)))
function draw(){
 const c=list[at]
 el('meta').textContent=c.meta
 el('call').textContent=c.a+' → '+c.b+' · '+c.pick
 el('note').textContent=pct(c.p)+' forecast · '+c.lines
 el('bins').replaceChildren()
 c.timing.forEach((p,i)=>{
  const div=document.createElement('div');div.className='row'
  div.innerHTML='<span></span><span></span><div class=bar><i></i></div>'
  div.children[0].textContent=['Gun kill','Kill then traded','Kill at 1–3 s',
   'Late and untraded','Also first death'][i]
  div.children[1].textContent=pct(p);div.querySelector('i').style.width=pct(p)
  if(i===c.n)div.style.color='#f8ce70'
  el('bins').append(div)
 })
 el('team').textContent=c.side+' win · direct '+pct(c.direct)+' · sequence '+pct(c.price)
 el('odds').textContent='Both teams at the read'
 el('players').replaceChildren()
 const metric=+el('metric').value
 el('legend').textContent=metric===5?'Gun death in the next 3 s':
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
    i, j = g["i"][k], g["j"][k]
    f = z["frame"].iloc[r]
    p = z["p"][r]
    names = [name(int(h)) for h in z["order"][r]]
    team = names[0][:-1]
    a, b = names[i], names[j]
    meta = f"{f['pair']} · {f['map'].title()} · R{f['round']} · Tick {z['tick'][r]}"
    roster = []
    for h, person in enumerate(names):
        x = z["pos"][r, 2, h]
        if x[5] <= 0:
            continue
        prev = z["past_index"][r]
        slot = z["order"][r, h]
        trail = z["past_events"][prev, :, slot].any(1)
        screen = z["past_view"][prev, :, slot, 5:] if slot < 5 else z["past_view"][prev, :, slot, :5]
        past = z["past_pos"][prev, :, slot]
        motion = np.linalg.norm(np.diff(past[:, :2], axis=0), axis=1).sum()
        flags = [f"{int(x[5])} HP", f"{motion:.0f} u moved", "".join("●" if v else "○" for v in trail)]
        if screen[-1].any():
            flags.append("View now")
        elif screen.any():
            flags.append("Earlier view")
        if x[14] > 0:
            flags.append("Flash report")
        if z["pulse"][r, h, 0]:
            flags.append("Shot")
        if z["pulse"][r, h, 1]:
            flags.append("Step")
        down = z["dead_ext"][r, slot]
        who = z["killer_ext"][r, slot]
        label = "Survived through review"
        if down <= 288:
            label = f"Fell +{down / 64:.2f} s"
            if who < 10:
                label += " to " + name(int(who))
        chance = p[h // 5, h % 5, :, 0].sum()
        roster.append([person, " · ".join(flags), float(x[5] / 100), float(min(x[7] / 10000, 1)), label, float(chance)])
    result = []
    for slot in np.argsort(z["dead_ext"][r]):
        tick = z["dead_ext"][r, slot]
        if tick > 288:
            break
        source = z["killer_ext"][r, slot]
        kill = name(int(source)) + " → " + name(slot) if source < 10 else name(slot) + " fell"
        result.append(f"+{tick / 64:.2f} s {kill}")
    if not result:
        result.append("No deaths")
    result.append(team + (" won" if z["win"][r] else " lost"))
    values = p[j // 5, j % 5, i % 5, [0, 2, 4, 5, 6]]
    index = {5: 3, 6: 4, 2: 1}[g["task"]]
    v = z["winprice"]
    lines = "3 s forecast · 4.5 s review · paused 0.50 s after a gun death"
    return dict(
        meta=meta,
        a=a,
        b=b,
        lines=lines,
        friends=roster,
        p=float(g["p"][k]),
        n=index,
        timing=list(map(float, values)),
        pick={3: "Late untraded", 4: "First and late", 1: "Kill then traded"}[index],
        ok=bool(g["ok"][k]),
        side=team,
        price=float(v["tree"][r]),
        direct=float(v["direct"][r]),
        result=" · ".join(result),
    )


def main():
    result = []
    for g in calls():
        rows = [case(g, k) for k in np.argsort(-g["p"])]
        for good in (True, False):
            e = next(q for q in rows if q["ok"] == good)
            print(g["key"], e["meta"], e["a"], e["b"], e["pick"], round(e["p"], 3), e["result"])
        result.append(dict(rows=rows, hits=int(g["ok"].sum()), avg=float(g["p"].mean())))
    file = OUT / "dueldesk_local" / "iolite.html"
    file.parent.mkdir(exist_ok=True)
    file.write_text(
        PAGE.replace("__DATA__", json.dumps(result, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    main()
