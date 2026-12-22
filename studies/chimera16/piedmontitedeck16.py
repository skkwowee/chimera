"""Piedmontite. Spectator cover review."""

import json

import numpy as np
from history16 import development
from piedmontitecalls16 import OUT, lists

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Piedmontite · Cover fire</title><style>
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
<p>At injury, which ally will hit the attacker in the next half second?</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p>
<p id=team></p><small id=odds></small>
<label>Compare <select id=metric>
<option value=3>Fire in 0.5 s</option><option value=2>Damage in 0.5 s</option></select></label>
<p id=legend></p>
<div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>What counts as a hit?</summary>
<p>The helper’s first gun damage in the next half second must include the attacker.
The victim can already have died. One call per round per list. Filters overlap.
Delay means the victim lacks a loaded gun or has an estimated delay above eight ticks.
Cue filters require no recent helper shot and a nearby opposing report within half a second.
Sight, timers and sounds are estimates. Both teams’ hidden data are for spectator review only.
We cannot tell what players saw or heard. Win forecasts refer to the injured team.
The comparison model estimates each target separately and normalizes afterward.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['Support','Delay','Step cue','Gun cue']
data.forEach((g,i)=>el('mode').add(new Option(titles[i]+' · '+pct(g.cut),i)))
function draw(){
 const c=list[at]
 el('meta').textContent=c.meta
 el('call').textContent=c.helper+' hits '+c.name+' · '+pct(c.p)
 el('note').textContent=c.helper+' fires '+pct(c.first)+' · damages any rival '+pct(c.mass)
 +' · hits '+c.name+' first '+pct(c.p)+' · independent estimate '+pct(c.ref)
 el('team').textContent=c.info
 el('odds').textContent=c.side+' win · material and sites '+pct(c.base)+' · projected counts '+pct(c.team)
 el('players').replaceChildren()
 const metric=+el('metric').value
 el('legend').textContent=metric===3?'Chance of firing in half a second.'
 :'Chance of hitting any opponent in half a second.'
 c.friends.forEach(row=>{
 const [name,flags]=row,p=row[metric]
 const div=document.createElement('div');div.className='row'
 div.innerHTML='<span></span><small></small><span></span><div class=bar><i></i></div>'
 div.children[0].textContent=name;div.children[1].textContent=flags;div.children[2].textContent=pct(p)

 div.querySelector('i').style.width=pct(p)
 if(name===c.name)div.style.color='#f8ce70'
 if(name===c.victim)div.style.color='#c5a8f7'
 if(name===c.helper)div.style.color='#65d4bd'
 el('players').append(div)})
 el('num').textContent=(at+1)+' / '+list.length;el('answer').textContent='';el('show').textContent='Reveal'
}
function reset(){
 const g=data[+el('mode').value];list=g.rows.filter(c=>!el('miss').checked||!c.ok);at=0
 el('rate').textContent=g.hits+' of '+g.rows.length+' correct · '+pct(g.avg)+' predicted · '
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
 const tick=c.friends[i][5]
 const hint=document.createElement('strong')
 hint.style.display='block'
 hint.textContent=tick>128?'No shot in window':'Fired at +'+(tick/64).toFixed(3)+' s'
 hint.textContent+=' · '+c.friends[i][4];node.append(hint)
})}
reset()
</script></html>"""


def name(a):
    return ("T" if a < 5 else "CT") + str(a % 5 + 1)


def main():
    d = development()[0]
    result = []
    for g in lists():
        z, k, c, ix, p, q, good = [g[field] for field in ("z", "key", "cut", "i", "p", "base", "ok")]
        rows = []
        marks = set()
        nextshot = z["start"]
        for pos in np.argsort(-p):
            j = ix[pos]
            helper, source, target = g["h"][pos], g["a"][pos], g["v"][pos]
            entry = d.iloc[z["r"][j]]
            meta = f"{entry['map'].title()} · R{entry['round']} · Tick {z['tick'][j]}"
            meta += f" · {name(source)} injured {name(target)}"
            roster = []
            for h in np.flatnonzero(z["ten_live"][j]):
                tags = [f"{int(z['data'][j, h, 0])} HP", str(z["gun"][j, h])]
                tags.append(f"Delay {z['wait'][j, h] / 64:.2f} s" if z["loaded"][j, h] else "No loaded gun recorded")
                if z["ear_own"][j, h].any():
                    tags.append("Fired")
                for n, title in enumerate(["Step cue", "Gun cue"]):
                    if z["ear_near"][j, h, n].any():
                        tags.append(title)
                times = z["damage"][j, h]
                now = times.min()
                hits = " + ".join([name(s + 5 * (1 - h // 5)) for s in np.flatnonzero(times == now)])
                note = f"Hit {hits} at +{now / 64:.3f} s" if now <= 32 else "No damage in 0.5 s"
                roster.append(
                    [
                        name(h),
                        " · ".join(tags),
                        float(z["fast"][j, h]),
                        float(z["shot"][j, h]),
                        note,
                        int(nextshot[j, h]),
                    ]
                )
            sight = z["edge"][j, helper, source % 5, 13] > 0
            info = name(helper) + (" may see " if sight else " has no estimated sight of ") + name(source)
            delta = g["lead"][pos]
            outcome = (
                f"{name(helper)} hit {name(source)} at +{delta / 64:.3f} s"
                if delta <= 32
                else f"No quick hit on {name(source)} by {name(helper)}"
            )
            events = []
            for h in np.flatnonzero(z["ten_death"][j] <= 128):
                dt = z["ten_death"][j, h]
                candidates = np.flatnonzero((z["frag"][j, :, h % 5] == dt) & (np.arange(10) // 5 != h // 5))
                record = f"{name(candidates[0])} killed {name(h)}" if len(candidates) else f"{name(h)} fell"
                events.append((dt, h, f"{record} +{dt / 64:.3f} s"))
            answer = [outcome] + ([e[2] for e in sorted(events)] or ["No deaths by deadline"])
            side = ("T", "CT")[int(z["side"][j])]
            answer.append(side + (" won" if z["win"][j] else " lost"))
            for who in dict.fromkeys([source, helper]):
                dt = nextshot[j, who]
                answer.append(
                    name(who) + (f" next fired +{dt / 64:.3f} s" if dt <= 128 else " no later shot in window")
                )
            case = dict(
                meta=meta,
                name=name(source),
                victim=name(target),
                p=float(p[pos]),
                ref=float(q[pos]),
                first=float(z["shot"][j, helper]),
                mass=float(z["fast"][j, helper]),
                helper=name(helper),
                ok=bool(good[pos]),
                side=side,
                team=float(z["price"][j]),
                base=float(z["direct"][j]),
                info=info,
                friends=roster,
                result=" · ".join(answer),
            )
            if case["ok"] not in marks or (g["changed"][pos] and good[pos]):
                marks.add(case["ok"])
                print(k, {key: u for key, u in case.items() if key != "friends"}, flush=True)
            rows.append(case)
        assert len(marks) == 2
        result.append(
            dict(cut=c, rows=rows, avg=float(np.mean([a["p"] for a in rows])), hits=sum(a["ok"] for a in rows))
        )
    data = json.dumps(result, allow_nan=False, ensure_ascii=False).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local" / "piedmontite.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(PAGE.replace("__DATA__", data))


if __name__ == "__main__":
    main()
