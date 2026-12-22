"""Allanite. Two-second survival drill."""

import json

import numpy as np
from allanitecalls16 import OUT, calls

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Allanite · Simultaneous fights</title><style>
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
<p>On the strongest open line, who will fall in the next two seconds?</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p>
<p id=team></p><small id=odds></small>
<label>Compare <select id=metric>
<option value=3>Earlier model</option><option value=2>Death in 2 s</option></select></label>
<p id=legend></p>
<div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>What counts as a hit?</summary>
<p>Score both players’ survival through two seconds, regardless of who kills them.
Separate fights include at least two pairs without a common player. Shared lines involve
a common player. The last list requires a top outcome probability of at least 60%.
One call per round per list. The lists overlap. Each active pair contributes a penalty
for both surviving. The earlier model omits that penalty. Active lines use aim, weapon
availability, range, walls, smoke and flash estimates. We cannot know which cues a
player noticed. This drill includes hidden opponents for spectator review only.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['Multiple lines','Separate fights','Shared lines','High confidence']
data.forEach((g,i)=>el('mode').add(new Option(titles[i],i)))
function draw(){
 const c=list[at]
 el('meta').textContent=c.meta
 el('call').textContent=c.a+' looking toward '+c.b
 el('note').textContent='Open pairs · '+c.lines
 el('team').textContent='Forecast · '+c.pick+' '+pct(c.p)+' · earlier '+pct(c.q)
 el('odds').textContent=c.side+' win · direct '+pct(c.direct)+' · forecast casualties '+pct(c.price)
 el('players').replaceChildren()
 const metric=+el('metric').value
 el('legend').textContent='Death within two seconds · '+(metric===3?'earlier model':'active line penalty')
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
    t = z["t"]
    row = g["rows"][k]
    f = z["d"].iloc[z["r"][row]]
    tags = [name(int(h)) for h in t["order"][row]]
    i, j = g["i"][k], g["j"][k]
    ti, tj = t["threat"][row], t["hero"][row]
    side = tags[tj][:-1]
    meta = f"{f['map'].title()} · R{f['round']} · Tick {t['clock'][row]} · {tags[ti]} injured {tags[tj]}"
    pairs = [f"{tags[int(edge // 5)]} / {tags[int(edge % 5 + 5)]}" for edge in np.flatnonzero(z["mask"][row])]
    roster = []
    events = []
    for h in np.flatnonzero(t["live"][row]):
        dt = t["dt"][row, h]
        flags = [f"{int(t['pos'][row, h, 3, 5])} HP"]
        if t["pos"][row, h, 3, 14] > 0:
            flags.append("Flash report")
        sig = t["signal"][row, h, :4].any(0)
        for n, title in ((0, "Fired"), (4, "Step cue"), (5, "Gun cue")):
            if sig[n]:
                flags.append(title)
        answer = "Survived"
        if dt <= 128:
            killer = z["killer"][row, h]
            actor = tags[(1 - h // 5) * 5 + killer] if killer < 5 else None
            answer = f"Fell at +{dt / 64:.3f} s"
            record = f"{actor} killed {tags[h]}" if actor else f"{tags[h]} fell"
            events.append((dt, record + f" +{dt / 64:.3f} s"))
        roster.append(
            [tags[h], " · ".join(flags), float(z["p"]["death"][row, h]), float(z["base"]["death"][row, h]), answer]
        )
    result = [msg for _, msg in sorted(events)] or ["No further losses"]
    result.append(side + (" won" if z["y"][row] else " lost"))
    labels = ["Both live", tags[i] + " falls", tags[j] + " falls", "Both fall"]
    n = g["pick"][k]
    return dict(
        meta=meta,
        a=tags[i],
        b=tags[j],
        lines=" · ".join(pairs),
        friends=roster,
        p=float(g["p"][k, n]),
        q=float(g["q"][k, n]),
        pick=labels[n],
        ok=bool(g["ok"][k]),
        side=side,
        price=float(z["price"][row]),
        direct=float(z["direct"][row]),
        result=" · ".join([labels[g["label"][k]], *result]),
    )


def main():
    result = []
    for title, g in zip(("Multiple", "Separate", "Shared", "High"), calls(), strict=True):
        rows = [case(g, k) for k in np.argsort(-g["p"].max(1))]
        for good in (True, False):
            e = next(q for q in rows if q["ok"] == good)
            print(title, e["meta"], e["lines"], e["pick"], round(e["p"], 3), e["result"])
        result.append(dict(rows=rows, hits=int(g["ok"].sum()), avg=float(g["p"].max(1).mean())))
    file = OUT / "dueldesk_local" / "allanite.html"
    file.parent.mkdir(exist_ok=True)
    file.write_text(
        PAGE.replace("__DATA__", json.dumps(result, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    main()
