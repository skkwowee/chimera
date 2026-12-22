"""Brookite. Review estimated sightlines and opening damage in development replays."""

import json

import numpy as np
from brookitecalls16 import OUT, calls

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Brookite · Who gets the first sightline?</title><style>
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
<p>Who gets the first sightline? Forecast the next 1.5 seconds and inspect both players’ cues.</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p>
<div id=bins></div><p id=team></p><small id=odds></small>
<label>Compare <select id=metric>
<option value=3>Equipment</option><option value=2>Health</option></select></label>
<p id=legend></p>
<div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>Scoring the call</summary>
<p>Pick the first estimated opposing sightline of the two candidates. Samples are 125 ms apart.
Late means the first match is between 1 and 1.5 seconds. The combined call also requires
the viewer to fire first of the two and deal their first gun damage to that rival.
Either event may come first. Ties in sight or targets share forecast credit and any
matching pick scores. Tied shooters have no unique opener. First call per list per round.</p>
<p>All bars concern the named pair. Spectator only. Demo sightlines, flash and sound
reports cannot establish perception. Win odds are experimental.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['First view · 35%','Late view · 8%','View + hit · 15%']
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
  div.children[0].textContent=['View by 0.375 s','View at 0.50–0.875 s','View at 1–1.5 s',
  'First view','Opening hit','View + hit'][i]
  div.children[1].textContent=pct(p);div.querySelector('i').style.width=pct(p)
  if(i===c.n)div.style.color='#f8ce70'
  el('bins').append(div)
 })
 el('team').textContent=c.side+' win · direct '+pct(c.direct)+' · sequence '+pct(c.price)
 el('odds').textContent='Both teams at the read'
 el('players').replaceChildren()
 const metric=+el('metric').value
 el('legend').textContent=metric===3?'Equipment value · % of $10,000, capped':'Health · % of 100 HP'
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
    pair = z["i"][r] % 5
    a, b = names[pair[i]], names[j + 5]
    meta = f"{f['pair']} · {f['map'].title()} · R{f['round']} · Tick {z['tick'][r]}"
    roster = []
    for h, person in enumerate(names):
        x = z["pos"][r, 2, h]
        if x[5] <= 0:
            continue
        flags = [f"{int(x[5])} HP"]
        if x[14] > 0:
            flags.append("Flash report")
        events = []
        if h in pair:
            l = np.flatnonzero(pair == h)[0]
            flags.append("Candidate")
            if z["activity"][r, l, 0]:
                flags.append("Step cue")
            if z["activity"][r, l, 1]:
                flags.append("Gun cue")
            for field, label in [("fire", "Fired"), ("delay", "Hit"), ("incoming", "Hurt")]:
                tick = z[field][r, l]
                if tick <= 96:
                    events.append(f"{label} +{tick / 64:.2f} s")
        down = z["down"][r, h]
        events.append(f"Fell +{down / 64:.2f} s" if down <= 96 else "Survived")
        roster.append([person, " · ".join(flags), float(x[5] / 100), float(min(x[7] / 10000, 1)), " · ".join(events)])
    result = []
    look = [names[pair[left]] + " → " + names[right + 5] for left, right in np.argwhere(z["actual"][r].sum(2) > 0)]
    result.append(f"First estimated view +{z['lag'][r] / 64:.3f} s — " + ", ".join(look) if look else "No sampled view")
    for h in np.flatnonzero(z["label"][r, :, 0]):
        dest = [names[v + 5] for v in np.flatnonzero(z["weights"][r, h])]
        note = "hit " + ", ".join(dest) if dest else "did no gun damage"
        result.append(f"{names[pair[h]]} fired first of the pair and {note}")
    if len(result) == 1:
        result.append("No unique opener")
    result.append(team + (" won" if z["win"][r] else " lost"))
    v = z["seen"][r, i, j]
    values = [*v, v.sum(), p[i, 44 + j], p[i, 49 + j]]
    index = {"sight": 3, "late": 2, "same": 5}[g["key"]]
    v = z["winprice"]
    lines = f"{names[pair[0]]} or {names[pair[1]]} · 0.50 s after a gun death"
    return dict(
        meta=meta,
        a=a,
        b=b,
        lines=lines,
        friends=roster,
        p=float(g["p"][k]),
        n=index,
        timing=list(map(float, values)),
        pick={3: "First view", 2: "Late view", 5: "View + hit"}[index],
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
    file = OUT / "dueldesk_local" / "brookite.html"
    file.parent.mkdir(exist_ok=True)
    file.write_text(
        PAGE.replace("__DATA__", json.dumps(result, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    main()
