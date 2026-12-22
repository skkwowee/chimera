"""Epidote. Local friendly replay review with delayed outcomes."""

import json

import numpy as np
from epidotecalls16 import OUT, lists
from history16 import development

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Epidote · Cover after a kill</title><style>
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
<strong>CHIMERA 16 · EPIDOTE</strong>
<p>Pause half a second after a gun kill. Nobody on this side has an estimated opponent on screen.
Who has time to cover the next fight? Check the paths out of cover before revealing the result.</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p><div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>How to read this review</summary>
<p>First three lists use the next opposing gun kill in five seconds. Kill and live requires surviving another
two seconds or to round end. Fall unanswered means the friendly player dies and their killer survives that interval.
Trade and Repeat track only the first gun fight ending in a kill involving the previous killer. The teammate
must kill them or die to them respectively within 1.5 seconds of pause. Reveal follows this fight for up to
3.5 seconds. Ties miss. All times from pause.</p>
<p>On trade and repeat cards, Lane means an unobstructed line to a hypothetical point
ahead of the fallen teammate. Sidestep means another line could open from a nearby lateral offset.
Static walls only. Neither flag locates a rival or guarantees a safe move.
Check which player has support before judging a peek.</p>
<p>First qualifying pause per side and round in each list. Step and Gun mark possible anonymous reports.
Shared friendly information assumed. All percentages are estimates.
Side win compares the model using public equipment estimates to its
adjustment for possible next fights. Development replay only.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['Next kill','Kill and live','Fall unanswered','Trade','Repeat']
data.forEach((g,i)=>el('mode').add(new Option(titles[i]+' · '+pct(g.cut),i)))
function draw(){
 const c=list[at],m=+el('mode').value
 el('meta').textContent=c.meta
 el('call').textContent=c.name+' · '+titles[m]+' · '+pct(c.p)
 el('note').textContent=(m<3?'No reports · ':'Fan only · ')+pct(c.ref)+' · Side win '+pct(c.base)+' → '+pct(c.win)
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
    with np.load(OUT / "epidoteblend-strict-local.npz") as f:
        ledger, shift = f["neutral"], f["tactical"]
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
                if "strafe" in z:
                    if z["strafe"][a, 0] > 0:
                        flags.append("Lane")
                    if z["strafe"][a, 5] > 0:
                        flags.append("Sidestep")
                roster.append([name(who), " · ".join(flags), float(p[h, who % 5])])
            answer = []
            code = int(z["code"][j])
            if code < 90:
                actor = name(code // 18 + 5 * z["side"][j])
                act = "fell" if (code // 3) % 2 else "killed"
                answer.append(f"{actor} {act} +{z['delay'][j] / 64:.3f} s")
                fate = ["Killer survived", "Killer traded", "Other killer death"][code % 3]
                if code % 3:
                    fate += f" +{z['killer_fall'][j] / 64:.3f} s"
                answer.append(fate)
            else:
                answer.append("No unique qualifying kill")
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
    dest = OUT / "dueldesk_local" / "epidote.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(PAGE.replace("__DATA__", data))


if __name__ == "__main__":
    main()
