"""Jasper. Local spectator replay review with delayed outcomes."""

import json

import numpy as np
from history16 import development
from jaspercalls16 import OUT, lists

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Jasper · After a wound</title><style>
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
<strong>CHIMERA 16 · JASPER</strong>
<p>Spectator replay only · Both teams visible. Pause a quarter second after a gun hit.
Which player is likely to fall first? Check the angle covering the next teammate.</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p><div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>How to read this review</summary>
<p>First casualty in two seconds or to earlier round end. Outside selects a player beyond
the original pair. Exchange adds any opposing death in that window. This can be a separate
fight. Ties break by slot. Bars show joint probabilities for each living player.</p>
<p>View and sound are demo estimates. Replay only. The comparison removes view, aim
summaries and sound. Win compares material to forecast resources and site access from
the wounded side's perspective. One qualifying pause per side per round. Development only.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['First casualty','Outside first','Exchange','Outside exchange']
data.forEach((g,i)=>el('mode').add(new Option(titles[i]+' · '+pct(g.cut),i)))
function draw(){
 const c=list[at],m=+el('mode').value
 el('meta').textContent=c.meta
 el('call').textContent=c.name+' · '+titles[m]+' · '+pct(c.p)
 el('note').textContent='Reduced inputs · '+pct(c.ref)+' · Side win '+pct(c.base)+' → '+pct(c.win)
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
    with np.load(OUT / "jasperposition-strict-local.npz") as f:
        base, win = f["stock"], f["space"]
        keys = {k: f[k] for k in ("r", "tick", "v")}
    for z, k, c, p, ref, names, ix, good, _ in lists():
        for key, v in keys.items():
            np.testing.assert_array_equal(v, z[key])
        rows = []
        marks = set()
        for pos in np.argsort(-p[ix, names[ix]]):
            j = ix[pos]
            slot = names[j]
            entry = d.iloc[z["r"][j]]
            meta = f"{entry['map'].title()} · R{entry['round']} · Tick {z['tick'][j] + 16}"
            meta += f" · {name(z['v'][j])} wounded by {name(z['ten_k'][j])}"
            roster = []
            for a in np.flatnonzero(z["ten_live"][j]):
                flags = [f"{int(z['ten_x'][j, -1, a, 5])} HP"]
                if z["ten_sound"][j, a, 0].any():
                    flags.append("Step")
                if z["ten_sound"][j, a, 1].any():
                    flags.append("Gun")
                if z["ten_view"][j, a, :, 0].any():
                    flags.append("Possible view")
                if z["ten_events"][j, a, 0].any():
                    flags.append("Fired")
                roster.append([name(a), " · ".join(flags), float(p[j, a])])
            dt = z["ten_death"][j]
            answer = [f"{name(a)} fell +{dt[a] / 64:.3f} s" for a in np.argsort(dt, kind="stable") if dt[a] < 999]
            if not answer:
                answer.append("No casualty in the window")
            if z["code"][j] < 90 and z["code"][j] % 6 >= 4:
                answer.append("First responder traded")
            answer.append("Wounded side won" if z["win"][j] else "Wounded side lost")
            case = dict(
                meta=meta,
                name=name(slot),
                p=float(p[j, slot]),
                ref=float(ref[j, slot]),
                base=float(base[j]),
                win=float(win[j]),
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
    dest = OUT / "dueldesk_local" / "jasper.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(PAGE.replace("__DATA__", data))


if __name__ == "__main__":
    main()
