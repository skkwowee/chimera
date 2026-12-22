"""Citrine. Friendly-only paused replay cards. No enemy data serialized."""

import json

import numpy as np
from citrinenet16 import labels
from citrinewarning16 import OUT, RULES, development, load, outputs, select, targets

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Citrine · First contact</title><style>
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
<strong>CHIMERA 16 · CITRINE</strong>
<p>Pause half a second after a gun kill. Nobody on this side has an estimated opponent on screen.
Who might make contact first? Which teammate could help from cover?</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p><div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>How to read this review</summary>
<p>The first observer is the only teammate with a new potential view at the earliest positive sample
within 1.5 seconds, checked every eighth tick at 64 Hz. Ties miss. Each percentage includes being that
first observer. A hit requires firing at or after the sample and damaging a sampled opponent within one second.
Survival and death use that deadline or round end. A trade means a teammate kills the observer's gun killer
with a gun in the following second.</p>
<p>Clean requires a full second to that view and no gunshot or opposing gun damage anywhere in ticks 1 through 63.
Step and gun flags summarize estimated anonymous reports over half a second. Sight and hearing remain uncertain.
Friendly sharing assumed. First call per round and side per list. Development only.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['First view','Hit and survive','First view then death','Clean first view','Clean hit and survive']
data.forEach((g,i)=>el('mode').add(new Option(titles[i]+' · '+pct(g.cut),i)))
function draw(){
 const c=list[at],m=+el('mode').value
 el('meta').textContent=c.meta
 el('call').textContent=c.name+' · '+titles[m]+' · '+pct(c.p)
 el('note').textContent='Same player without anonymous reports · '+pct(c.ref)
 el('players').replaceChildren()
 c.friends.forEach(([name,flags,p])=>{
 const div=document.createElement('div');div.className='row'
 div.innerHTML='<span></span><small></small><span></span><div class=bar><i></i></div>'
 div.children[0].textContent=name;div.children[1].textContent=flags;div.children[2].textContent=pct(p)
 div.querySelector('i').style.width=pct(p)
 if(name===c.name)div.style.color='#f8ce70'
 el('players').append(div)})
 el('num').textContent=(at+1)+' / '+list.length;el('answer').textContent='';el('show').textContent='Reveal'
}
function reset(){
 const g=data[+el('mode').value];list=g.rows.filter(c=>!el('miss').checked||!c.ok);at=0
 el('rate').textContent=g.hits+' of '+g.rows.length+' correct · '+pct(g.avg)+' predicted · '
 +pct(g.hits/g.rows.length)+' observed'
 draw()
}
el('mode').onchange=el('miss').onchange=reset
el('next').onclick=()=>{at=(at+1)%list.length;draw()}
el('prev').onclick=()=>{at=(at+list.length-1)%list.length;draw()}
el('show').onclick=()=>{const c=list[at];if(el('answer').textContent){draw();return}
el('answer').textContent=(c.ok?'Correct. ':'Miss. ')+c.result;el('show').textContent='Hide'}
reset()
</script></html>"""


def name(a):
    return ("T" if a < 5 else "CT") + str(a % 5 + 1)


def main():
    z = load()
    d = development()[0]
    y = targets(z)
    p, ref = outputs(z)
    trade = labels(z)[1]
    start = z["size"].cumsum() - z["size"]
    result = []
    for k, c in RULES:
        rows = []
        ix = select(z, p[k], c)
        marks = set()
        for j in ix[np.argsort(-p[k][ix].max(1))]:
            slot = p[k][j].argmax()
            entry = d.iloc[z["r"][j]]
            meta = f"{entry['map'].title()} · Round {entry['round']} · Tick {z['tick'][j]}"
            roster = []
            for a in range(start[j], start[j] + z["size"][j]):
                who = z["slot"][a]
                flags = [f"{int(z['past'][a, -1, 5])} HP"]
                for q, word in zip(z["cue"][a], ["Step", "Gun"], strict=True):
                    if q.any():
                        flags.append(word)
                if z["screens"][a].any():
                    flags.append("Prior view")
                if z["x"][a, 13]:
                    flags.append("Fired")
                roster.append([name(who), " · ".join(flags), float(p[k][j, who % 5])])
            answer = []
            if z["event"][j]:
                answer.append(name(z["name"][j]) + " first")
                for word, t in [
                    ("View", z["lag"]),
                    ("Fired before view", z["pre"]),
                    ("Fired", z["fire"]),
                    ("Hit", z["hp"]),
                    ("Fell", z["fall"]),
                    ("Traded", trade),
                ]:
                    if t[j] != 999:
                        answer.append(f"{word} +{t[j] / 64:.3f} s")
                answer.append("Clean" if z["target_late"][j] else "No clean second")
            else:
                answer.append("No unique first observer")
            answer.append("Side won" if z["win"][j] else "Side lost")
            case = dict(
                meta=meta,
                name=name(slot + 5 * z["side"][j]),
                p=float(p[k][j, slot]),
                ref=float(ref[k][j, slot]),
                ok=bool(y[k][j, slot]),
                friends=roster,
                result=" · ".join(answer),
            )
            if case["ok"] not in marks:
                marks.add(case["ok"])
                print(k, case, flush=True)
            rows.append(case)
        assert len(marks) == 2
        result.append(
            dict(cut=c, rows=rows, avg=float(np.mean([a["p"] for a in rows])), hits=sum(a["ok"] for a in rows))
        )
    data = json.dumps(result, allow_nan=False, ensure_ascii=False).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local" / "citrine.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(PAGE.replace("__DATA__", data))


if __name__ == "__main__":
    main()
