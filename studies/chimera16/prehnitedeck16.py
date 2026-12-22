"""Prehnite. Which side loses fewer players? Development spectator review."""

import json

import numpy as np
from prehnitecalls16 import OUT, calls

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Prehnite · Who wins the exchange?</title><style>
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
<p>After a shot, which side loses fewer players? Review guns and cues, then reveal the next two seconds.</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p>
<div id=bins></div><p id=team></p><small id=odds></small>
<label>Compare <select id=metric>
<option value=3>Expected HP in 2 s</option><option value=2>Death in 2 s</option></select></label>
<p id=legend></p>
<div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>What counts as a hit?</summary>
<p>The exchange list predicts fewer new deaths for one side over two seconds, counting ties as misses.
The risk list names a player likely to die. Quiet also requires no estimated opposing view at
the pause, no personal gunfire or gun damage in the past half second and no direct role in the
initial hit. Each list keeps its first call per round. The same round can appear in multiple lists.</p>
<p>Each health bar averages over survival and death, with deaths worth zero HP. Delays estimate
when an active loaded gun could fire again. The three team bars count new deaths since this
pause. The round estimate uses predicted casualties and bomb recovery. Both teams' hidden
information is present. Estimated sights, smoke, flashes and sound cues do not establish
what anyone perceived. For spectator review only.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['Exchange · 60%','Risk · 70%','Quiet · 15%']
data.forEach((g,i)=>el('mode').add(new Option(titles[i],i)))
function draw(){
 const c=list[at]
 el('meta').textContent=c.meta
 el('call').textContent=c.b+' '+c.pick
 el('note').textContent=pct(c.p)+' forecast · '+c.lines
 el('bins').replaceChildren()
 c.timing.forEach((p,i)=>{
  const div=document.createElement('div');div.className='row'
  div.innerHTML='<span></span><span></span><div class=bar><i></i></div>'
  div.children[0].textContent=[c.side+' loses fewer','Tied losses',c.enemy+' loses fewer'][i]
  div.children[1].textContent=pct(p);div.querySelector('i').style.width=pct(p)
  if(i===c.n)div.style.color='#f8ce70'
  el('bins').append(div)
 })
 el('team').textContent=c.side+' round win · Dioptase '+pct(c.direct)+' · Prehnite '+pct(c.price)
 el('odds').textContent='Living players at impact · Approximate cues and gun delays'
 el('players').replaceChildren()
 const metric=+el('metric').value
 el('legend').textContent=metric===3?'Expected remaining HP including deaths':'Chance of death within two seconds'
 c.friends.forEach(row=>{
 const [name,flags]=row,p=row[metric]
 const div=document.createElement('div');div.className='row'
 div.innerHTML='<span></span><small></small><span></span><div class=bar><i></i></div>'
 div.children[0].textContent=name;div.children[1].textContent=flags;
 div.children[2].textContent=metric===3?Math.round(p*100)+' HP':pct(p)

 div.querySelector('i').style.width=pct(p)
 if(c.b===name||c.b===name.slice(0,-1))div.style.color='#f8ce70'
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
    t = z["t"]
    row = g["rows"][k]
    f = z["d"].iloc[z["r"][row]]
    tags = [name(int(h)) for h in t["order"][row]]
    j = g["j"][k]
    ti, tj = t["threat"][row], t["hero"][row]
    side = tags[tj][:-1]
    meta = f"{f['map'].title()} · R{f['round']} · Tick {t['clock'][row]} · {tags[ti]} injured {tags[tj]}"
    roster = []
    events = []
    for h in np.flatnonzero(t["live"][row]):
        dt = t["dt"][row, h]
        item = z["item"][row, h]
        flags = [f"{int(t['pos'][row, h, 3, 5])} HP", str(item or "Unknown item").upper()]
        delay = z["wait"][row, h]
        if delay > 0:
            flags.append(f"Delay ≈ {delay / 64:.2f} s")
        if t["pos"][row, h, 3, 14] > 0:
            flags.append("Flash report")
        if z["view"][row, h]:
            flags.append("Possible view")
        if t["geom"][row, 3, h, (np.arange(10) // 5) != (h // 5), 2].any():
            flags.append("Smoke on a line")
        sig = t["signal"][row, h, :4].any(0)
        for idx, label in ((0, "Fired"), (4, "Step cue"), (5, "Gun cue")):
            if sig[idx]:
                flags.append(label)
        records = []
        fire = z["shot"][row, h]
        if fire <= 128:
            records.append(f"Shot +{fire / 64:.3f} s")
        hurt = z["hurt"][row, h]
        if hurt <= 128:
            records.append(f"Hurt +{hurt / 64:.3f} s")
        if dt <= 128:
            killer = z["labels"]["who"][row, h] % 6
            actor = tags[(1 - h // 5) * 5 + killer] if killer < 5 else None
            msg = f"{actor} killed {tags[h]}" if actor else f"{tags[h]} fell"
            if z["labels"]["returned"][row, 5 * h : 5 * h + 5].any():
                msg += " (traded)"
            records.append(f"Fell +{dt / 64:.3f} s")
            events.append((dt, msg + f" +{dt / 64:.3f} s"))
        else:
            records.append(f"Survived with {round(z['last'][row, h] * 100)} HP")
        roster.append(
            [tags[h], " · ".join(flags), float(z["p"]["death"][row, h]), float(z["after"][row, h]), " · ".join(records)]
        )
    result = [msg for _, msg in sorted(events)] or ["No further losses"]
    result.append(side + (" won" if z["y"][row] else " lost"))
    edge = g["key"] == "edge"
    enemy = tags[ti][:-1]
    ix = 2 * int(g["side"][k]) if edge else -1
    forecast = z["after"][row].reshape(2, 5).sum(1) * 100
    lines = f"Expected team HP · {side} {forecast[0]:.0f} · {enemy} {forecast[1]:.0f}"
    title = [side, enemy][int(j)] if edge else tags[j]
    return dict(
        meta=meta,
        b=title,
        lines=lines,
        friends=roster,
        p=float(g["p"][k]),
        n=ix,
        timing=z["edges"][row, ::-1].tolist(),
        pick="lose fewer players" if edge else "falls within two seconds",
        ok=bool(g["ok"][k]),
        side=side,
        enemy=enemy,
        price=float(z["current"][row]),
        direct=float(z["previous"][row]),
        result=" · ".join(result),
    )


def main():
    result = []
    for g in calls():
        rows = [case(g, k) for k in np.argsort(-g["p"])]
        for good in (True, False):
            e = next(q for q in rows if q["ok"] == good)
            print(g["key"], e["meta"], e["b"], e["pick"], round(e["p"], 3), e["result"])
        result.append(dict(rows=rows, hits=int(g["ok"].sum()), avg=float(g["p"].mean())))
    file = OUT / "dueldesk_local" / "prehnite.html"
    file.parent.mkdir(exist_ok=True)
    file.write_text(
        PAGE.replace("__DATA__", json.dumps(result, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    main()
