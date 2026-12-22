"""Axinite. Local friendly replay review with delayed outcomes."""

import json

import numpy as np
from axinitecalls16 import OUT, lists
from history16 import development

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Axinite · After a wound</title><style>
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
<strong>CHIMERA 16 · AXINITE</strong>
<p>Pause 0.594 s after a teammate takes damage. Which helper could respond?
Compare personal reports with two estimates of what the team could share.</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p><div id=players></div>
<p id=team></p><small id=odds></small></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>How to read this review</summary>
<p>Each list keeps the first qualifying call per round. Return damage and first replies
consider quiet helpers with no estimated enemy on screen at any tick since the wound and no shot yet.
Other lists consider all living teammates except the wounded player. Each row describes an eligible
teammate.
The three estimates use the same activity and pose history.
Each model was trained separately. Personal uses the helper’s own estimated gun cues.
Delayed also uses other friendly reports through +16, assuming a quarter second to relay
each completed bin. Instant lets all reports through +32 arrive immediately.
Friendly poses and wound telemetry are immediate throughout. The highlighted player
and all bars use delayed reports. These are independent forecasts and need not sum to 100%.</p>
<p>Return damage means hitting the original shooter. Hit and live adds survival.
First reply identifies the first quiet helper to damage the original shooter. Ties qualify.
Yaw change measures the net horizontal turn since the wound.
A trade requires killing that shooter after losing the wounded player and surviving.
The deadline is +128 or round end. Event times after reveal start at the pause.</p>
<p>The balance forecast compares future losses on each side from this pause to the deadline.
An even trade leaves the balance unchanged. Round forecasts use friendly material
and public counts, then add team context. Differences are associations
and cannot price a particular player's choice. Shared telemetry and
estimated sound and sight cannot establish perception.
Development replays only. Review the misses before drawing conclusions.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['Fire','Return damage','Hit and live','First reply','Trade and live','Fall']
data.forEach((g,i)=>el('mode').add(new Option(titles[i]+' · '+pct(g.cut),i)))
function draw(){
 const c=list[at],m=+el('mode').value
 el('meta').textContent=c.meta
 el('call').textContent=c.name+' · '+titles[m]+' · '+pct(c.p)
 el('note').textContent='Personal '+pct(c.ref)+' · delayed '+pct(c.p)+' · instant '+pct(c.first)
 +' · '+c.heard+' possible initial listeners'
 el('team').textContent='Balance · improves '+pct(c.up)+' · worsens '+pct(c.down)+' · unchanged '+pct(1-c.up-c.down)
 el('odds').textContent='Side win · material '+pct(c.base)+' · with context '+pct(c.team)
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
    for z, p, q, k, c, mask, ix, good in lists():
        rows = []
        marks = set()
        for pos in np.argsort(-p[k][ix]):
            j = ix[pos]
            entry = d.iloc[z["r"][j]]
            victim = name(z["v"][j])
            meta = f"{entry['map'].title()} · R{entry['round']} · Tick {z['tick'][j] + 38} · {victim} wounded"
            mates = (z["r"] == z["r"][j]) & (z["tick"] == z["tick"][j]) & (z["v"] == z["v"][j]) & mask
            roster = []
            for a in np.flatnonzero(mates):
                tags = [str(int(z["hp"][a])) + " HP"]
                if z["quiet"][a]:
                    tags.append("Quiet")
                if z["seen"][a]:
                    tags.append("Possible sight")
                if z["fired"][a]:
                    tags.append("Fired")
                tags.append(str(round(z["turn"][a])) + "° turn")
                if z["onset"][a]:
                    tags.append("Initial gun cue")
                if z["later"][a]:
                    tags.append("Later gun cue")
                if z["step"][a]:
                    tags.append("Possible step")
                roster.append([name(z["j"][a]), " · ".join(tags), float(p[k][a])])
            events = []
            for key, title in (
                ("damage", "Took damage"),
                ("given", "Dealt damage"),
                ("shot", "First shot"),
                ("hit", "Return damage"),
                ("finish", "Killed original shooter"),
                ("lost", "Helper fell"),
            ):
                dt = z[key][j]
                if dt <= 128:
                    events.append((dt, f"{title} +{(dt - 38) / 64:.3f} s"))
            answer = [v for _, v in sorted(events)] or ["None of the listed actions"]
            if z["trade"][j]:
                answer.append("Surviving trade")
            if k == "owner" and not good[pos]:
                answer.append("Another quiet teammate replied first" if z["hit"][j] < 999 else "No personal reply")
            answer.append(f"Change in player balance {z['net'][j]:+d}")
            answer.append("Side won" if z["win"][j] else "Side lost")
            case = dict(
                meta=meta,
                name=name(z["j"][j]),
                p=float(p[k][j]),
                ref=float(q[k][j]),
                ok=bool(good[pos]),
                first=float(z["instant"][k][j]),
                heard=int(z["listeners"][j]),
                team=float(z["context"][j]),
                base=float(z["material"][j]),
                up=float(z["advance"][j]),
                down=float(z["decline"][j]),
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
    dest = OUT / "dueldesk_local" / "axinite.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(PAGE.replace("__DATA__", data))


if __name__ == "__main__":
    main()
