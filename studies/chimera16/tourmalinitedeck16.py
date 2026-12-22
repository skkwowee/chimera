"""Tourmalinite. Local spectator replay review with delayed outcomes."""

import json

import numpy as np
from history16 import development
from tourmalinitecalls16 import OUT, lists

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Tourmalinite · Cover the site</title><style>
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
<strong>CHIMERA 16 · TOURMALINITE</strong>
<p>Offline spectator replay · Both teams visible. Pause 0.5 s after damage.
Who outside the original duel will move closer to the site under greater T pressure?</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p><div id=players></div>
<p id=team></p><small id=odds></small></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>How to read this review</summary>
<p>Entry means starting outside 850 route units and being alive within that range 1.5 seconds later.
Advance and withdrawal use a change of 0.06 in access, measured as exp(−distance / 850).
The site is fixed at the pause using summed T access. A round ending before the check counts as a miss.</p>
<p>Kill and trade require survival to two seconds or round end. Trade means killing someone
who got a gun kill after this pause. The first qualifying alert per round includes
candidates from either side, excluding the shooter and victim. Access scores use
an estimated route to a radar region. Cues do not establish sight, hearing or intent.</p>
<p>Review only. These forecasts use opposing positions. Never use them for player advice.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['Enter range','Advance','Withdraw','Kill and live','Trade and live']
data.forEach((g,i)=>el('mode').add(new Option(titles[i]+' · '+pct(g.cut),i)))
function draw(){
 const c=list[at],m=+el('mode').value
 el('meta').textContent=c.meta
 el('call').textContent=c.name+' · '+titles[m]+' · '+pct(c.p)
 el('note').textContent=(m<3?'Without access history':'Without player messages')+' · '+pct(c.ref)
 el('team').textContent='Chance of falling in 2 s · '+pct(c.loss)
 el('odds').textContent=c.name+' side · round win '+pct(c.team)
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
    for z, k, c, mask, p, q, ix, jx, good, lag in lists():
        rows = []
        marks = set()
        for pos in np.argsort(-p[ix, jx]):
            i, j = ix[pos], jx[pos]
            entry = d.iloc[z["r"][i]]
            meta = f"{entry['map'].title()} · R{entry['round']} · Tick {z['tick'][i] + 32} · {name(z['v'][i])} wounded"
            roster = []
            for a in np.flatnonzero(mask[i]):
                tags = [str(round(z["32_ten_x"][i, -1, a, 5])) + " HP"]
                tags.append(f"Access {z['site'][i, a]:.2f}")
                if z["screen"][i, a]:
                    tags.append("Possible sight")
                if z["gun"][i, a]:
                    tags.append("Gun cue")
                if z["step"][i, a]:
                    tags.append("Step cue")
                roster.append([name(a), " · ".join(tags), float(p[i, a])])
            same = j // 5 == z["side"][i]
            answer = []
            if good[pos]:
                key = "First qualifying sample" if k not in ("safe", "trade") else "Kill"
                answer.append(f"{key} +{lag[pos] / 64:.3f} s")
            if z["active"][i, 2, j]:
                answer.append(f"Access at 1.5 s {z['arrival'][i, 2, j, 0]:.2f}")
            else:
                answer.append("Out of play at 1.5 s")
            if z["ten_y"][i, j, 2]:
                answer.append(f"Fell +{z['ten_death'][i, j] / 64:.3f} s")
            if z["ten_y"][i, j, 10]:
                answer.append("Surviving trade")
            answer.append("Side won" if z["win"][i] == same else "Side lost")
            wp = z["winprob"][i]
            case = dict(
                meta=meta,
                name=name(j),
                p=float(p[i, j]),
                ref=float(q[i, j]),
                ok=bool(good[pos]),
                loss=float(z["risk"][i, j]),
                team=float(wp if same else 1 - wp),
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
    dest = OUT / "dueldesk_local" / "tourmalinite.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(PAGE.replace("__DATA__", data))


if __name__ == "__main__":
    main()
