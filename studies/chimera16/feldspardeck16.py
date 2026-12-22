"""Feldspar. Local friendly replay review with delayed outcomes."""

import json

import numpy as np
from feldsparcalls16 import OUT, lists
from history16 import development

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Feldspar · Cover after a kill</title><style>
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
<strong>CHIMERA 16 · FELDSPAR</strong>
<p>Pause half a second after a gun kill. Nobody on this side has an estimated opponent on screen.
Who has time to cover the next fight? Check the paths out of cover before revealing the result.</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p><div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>How to read this review</summary>
<p>Start with the first unique opposing gun damage pair within 2.5 seconds. First hit names the dealer.
Kill and live requires finishing that same opponent by gun and surviving two seconds from damage or
to round end. Fall requires dying to the original shooter who stays alive through that interval.
Early notice names either friendly participant with at least half a second to any gun activity.</p>
<p>Return fire names the first other teammate damaging that shooter after a friendly wound.
Trade and live requires that helper to avenge the wounded player and survive. Same two-second deadline.
Ties miss. Times from pause. First call per round and side in each list. Side win compares equipment
estimates with a damage adjustment. Step and Gun are anonymous estimates only. Shared friendly
information assumed. Development replay only.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['First hit','Hit, kill and live','Fall to first hit dealer','Early notice','Return fire','Trade and live']
data.forEach((g,i)=>el('mode').add(new Option(titles[i]+' · '+pct(g.cut),i)))
function draw(){
 const c=list[at],m=+el('mode').value
 el('meta').textContent=c.meta
 el('call').textContent=c.name+' · '+titles[m]+' · '+pct(c.p)
 el('note').textContent=(m<3?'No reports · ':'Direct · ')+pct(c.ref)+' · Side win '+pct(c.base)+' → '+pct(c.win)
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
    d = development()[0]
    result = []
    with np.load(OUT / "feldsparprice-strict-local.npz") as f:
        ledger, shift = f["neutral"], f["hit"]
    for z, i, k, c, p, ref, names, ix, good in lists():
        start = z["size"].cumsum() - z["size"]
        rows = []
        marks = set()
        for pos in np.argsort(-p[ix].max(1)):
            h = ix[pos]
            j = i[h]
            slot = names[h]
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
                roster.append([name(who), " · ".join(flags), float(p[h, who % 5])])
            answer = []
            code = int(z["code"][j])
            if code < 180:
                actor = name(code // 36 + 5 * z["side"][j])
                act = "took damage" if (code // 6) % 2 else "dealt damage"
                answer.append(f"{actor} {act} +{z['delay'][j] / 64:.3f} s")
                answer.append(f"First gun activity +{z['lead'][j] / 64:.3f} s")
                for field, word in [("recipient", "Wounded player fell"), ("fall", "Shooter fell")]:
                    if z[field][j] < 999:
                        answer.append(f"{word} +{z[field][j] / 64:.3f} s")
                if z["finish"][j] < 999:
                    answer.append("Shooter finished the kill")
                if z["case"][j] < 150:
                    case_id = z["case"][j]
                    helper = name(case_id // 6 % 5 + 5 * z["side"][j])
                    answer.append(f"{helper} helped +{z['help_lag'][j] / 64:.3f} s")
                    if case_id % 6 >= 4:
                        answer.append("Traded")
                    answer.append("Helper fell" if case_id % 2 else "Helper survived")
            else:
                answer.append("No unique first gun damage pair")
            answer.append("Side won" if z["win"][j] else "Side lost")
            case = dict(
                meta=meta,
                name=name(slot + 5 * z["side"][j]),
                p=float(p[h, slot]),
                ref=float(ref[h, slot]),
                base=float(ledger[j]),
                win=float(shift[j]),
                ok=bool(good[pos]),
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
    dest = OUT / "dueldesk_local" / "feldspar.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(PAGE.replace("__DATA__", data))


if __name__ == "__main__":
    main()
