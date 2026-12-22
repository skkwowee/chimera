"""Monazite. Forecast delayed risks and inspect weapon state in development replays."""

import json

import numpy as np
from monazitecalls16 import OUT, calls

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Monazite · When does the danger arrive?</title><style>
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
<p>Review an injury. Check who is at risk in a specific interval, then reveal the next two
seconds.</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p>
<div id=bins></div><p id=team></p><small id=odds></small>
<label>Compare <select id=metric>
<option value=3>Death by tick 79</option><option value=2>Death in 2 s</option></select></label>
<p id=legend></p>
<div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>What counts as a hit?</summary>
<p>Each mode uses the first forecast over its threshold per round. Late covers all deaths from
ticks 80 through 128, including deaths by utility. No sight adds the requirement that the
selected player had no estimated enemy view at the call. The other two modes consider opposing
gun kills only. Earlier or later deaths miss. At 64 ticks a second these windows differ from
the time until first fire.</p>
<p>The six bars partition death by tick 128. The weapon delay estimates when a loaded weapon
can fire next. A blank means no delay is displayed. A weapon switch may change the estimate.
The round forecast uses joint casualty counts and bomb recovery. This view includes hidden
opponents and unconfirmed sight and sound estimates. Use it for spectator review
only.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['Late · 10%','No sight · 10%','Middle · 12%','Immediate · 20%']
data.forEach((g,i)=>el('mode').add(new Option(titles[i],i)))
function draw(){
 const c=list[at]
 el('meta').textContent=c.meta
 el('call').textContent=c.b+' falls · '+c.pick
 el('note').textContent=pct(c.p)+' in window · '+pct(c.any)+' by tick 128 · '+c.lines
 el('bins').replaceChildren()
 c.timing.forEach((p,i)=>{
  const div=document.createElement('div');div.className='row'
  div.innerHTML='<span></span><span></span><div class=bar><i></i></div>'
  div.children[0].textContent=['Gun · 1–8','Gun · 9–24','Gun · 25–48','Gun · 49–79',
   'Other · 1–79','All causes · 80–128'][i]
  div.children[1].textContent=pct(p);div.querySelector('i').style.width=pct(p)
  if(i===c.n)div.style.color='#f8ce70'
  el('bins').append(div)
 })
 el('team').textContent=c.side+' win · previous '+pct(c.direct)+' · updated '+pct(c.price)
 el('odds').textContent='Each living player’s risk of dying, with estimated gun delay'
 el('players').replaceChildren()
 const metric=+el('metric').value
 el('legend').textContent=metric===3?'By tick 79':'By tick 128'
 c.friends.forEach(row=>{
 const [name,flags]=row,p=row[metric]
 const div=document.createElement('div');div.className='row'
 div.innerHTML='<span></span><small></small><span></span><div class=bar><i></i></div>'
 div.children[0].textContent=name;div.children[1].textContent=flags;div.children[2].textContent=pct(p)

 div.querySelector('i').style.width=pct(p)
 if(c.b===name)div.style.color='#f8ce70'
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
        sig = t["signal"][row, h, :4].any(0)
        for idx, label in ((0, "Fired"), (4, "Step cue"), (5, "Gun cue")):
            if sig[idx]:
                flags.append(label)
        records = []
        fire = z["shot"][row, h]
        if fire <= 128:
            records.append(f"Shot +{fire / 64:.3f} s")
        if dt <= 128:
            killer = z["labels"]["who"][row, h] % 6
            actor = tags[(1 - h // 5) * 5 + killer] if killer < 5 else None
            msg = f"{actor} killed {tags[h]}" if actor else f"{tags[h]} fell"
            if z["labels"]["returned"][row, 5 * h : 5 * h + 5].any():
                msg += " (traded)"
            records.append(f"Fell +{dt / 64:.3f} s")
            events.append((dt, msg + f" +{dt / 64:.3f} s"))
        else:
            records.append("Survived")
        roster.append(
            [
                tags[h],
                " · ".join(flags),
                float(z["p"]["death"][row, h]),
                float(z["p"]["early"][row, h]),
                " · ".join(records),
            ]
        )
    result = [msg for _, msg in sorted(events)] or ["No further losses"]
    result.append(side + (" won" if z["y"][row] else " lost"))
    ix = g["col"]
    lines = f"Prior window risk {100 * g['old'][k]:.1f}%"
    labels = {0: "gun, ticks 1–8", 3: "gun, ticks 49–79", 5: "ticks 80–128"}
    return dict(
        meta=meta,
        b=tags[j],
        lines=lines,
        friends=roster,
        p=float(g["p"][k]),
        n=ix,
        any=float(z["p"]["death"][row, j]),
        timing=z["mass"][row, j].tolist(),
        pick=labels[ix],
        ok=bool(g["ok"][k]),
        side=side,
        price=float(z["price"][row]),
        direct=float(z["original"][row]),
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
    file = OUT / "dueldesk_local" / "monazite.html"
    file.parent.mkdir(exist_ok=True)
    file.write_text(
        PAGE.replace("__DATA__", json.dumps(result, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    main()
