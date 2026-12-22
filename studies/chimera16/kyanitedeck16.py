"""Kyanite. Local friendly replay review with delayed outcomes."""

import json

import numpy as np
from history16 import development
from kyanitecalls16 import OUT, lists

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Kyanite · After a wound</title><style>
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
<strong>CHIMERA 16 · KYANITE</strong>
<p>Pause a quarter second after a gun hit. Which quiet teammate could join the exchange?
Look for a safe second angle while the wounded teammate breaks contact.</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p><div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>How to read this review</summary>
<p>Identify the first other teammate to damage the same shooter within two seconds of pause.
Ties miss. New gun requires a silent half second before pause and another half second
before the first recorded shot, which must come by the hit. The one second list extends
the wait after pause. Any return drops these timing rules. Finish adds a kill on that shooter.
Trade and live also requires avenging the injured teammate and surviving. Round end stops the clock.</p>
<p>Step, Gun and possible view are estimates. Teammates are assumed to share information.
Win compares a direct forecast with the mean of two forecasts over possible casualty outcomes.
Near center means within seven degrees horizontally.
View change tracks only a possible screen change between injury and pause.
This offline review includes misses. A suggested name is a discussion prompt.
First qualifying pause per round and side in each list. Development only.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['New gun','New gun after 1 s','New gun and live',
'New gun and finish','New gun, trade and live','Any return']
data.forEach((g,i)=>el('mode').add(new Option(titles[i]+' · '+pct(g.cut),i)))
function draw(){
 const c=list[at],m=+el('mode').value
 el('meta').textContent=c.meta
 el('call').textContent=c.name+' · '+titles[m]+' · '+pct(c.p)
 el('note').textContent='Without sensory estimates · '+pct(c.ref)+' · Side win '+pct(c.base)+' → '+pct(c.win)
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
    with np.load(OUT / "hematiteprice-strict-local.npz") as f:
        base, win = f["direct"], f["blend"]
        keys = {k: f[k] for k in ("r", "tick", "v")}
    for z, i, k, c, p, ref, names, ix, good in lists():
        for key in keys:
            np.testing.assert_array_equal(keys[key], z[key][i])
        rows = []
        marks = set()
        for pos in np.argsort(-p[ix].max(1)):
            j = ix[pos]
            h = np.searchsorted(i, j)
            slot = names[j]
            entry = d.iloc[z["r"][j]]
            victim = name(z["v"][j])
            meta = f"{entry['map'].title()} · R{entry['round']} · Tick {z['tick'][j] + 16}"
            meta += f" · {victim} wounded · {int(z['injured_hp'][j])} HP"
            roster = []
            for a in np.flatnonzero(z["live"][j]):
                flags = [f"{int(z['flags'][j, a, 2])} HP"]
                if z["notes"][j, a, 0].any():
                    flags.append("Step")
                if z["notes"][j, a, 1].any():
                    flags.append("Gun")
                if z["screen"][j, a] and not z["strips"][j, a, 1].any():
                    flags.append("View gained")
                elif z["screen"][j, a]:
                    flags.append("Possible view")
                elif z["strips"][j, a, 1].any():
                    flags.append("View lost")
                if z["strips"][j, a, -1, 2]:
                    flags.append("Near center")
                if z["flags"][j, a, 1]:
                    flags.append("Fired")
                roster.append([name(a + 5 * z["side"][j]), " · ".join(flags), float(p[j, a])])
            answer = []
            code = int(z["code"][j])
            if code < 90:
                actor = name(code // 18 + 5 * z["side"][j])
                answer.append(f"{actor} hit +{z['lag'][j] / 64:.3f} s")
                if z["shot"][j] <= z["lag"][j]:
                    answer.append(f"First shot +{z['shot'][j] / 64:.3f} s")
                answer.append("New gun" if z["fresh"][j] else "Timing rule failed")
                if code % 6 >= 2:
                    answer.append(f"Kill +{z['kill'][j] / 64:.3f} s")
                if code % 6 >= 4:
                    answer.append("Trade")
                answer.append("Helper fell" if code % 2 else "Helper survived")
            else:
                answer.append("No unique return")
            answer.append("Side won" if z["win"][j] else "Side lost")
            case = dict(
                meta=meta,
                name=name(slot + 5 * z["side"][j]),
                p=float(p[j, slot]),
                ref=float(ref[j, slot]),
                base=float(base[h]),
                win=float(win[h]),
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
    dest = OUT / "dueldesk_local" / "kyanite.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(PAGE.replace("__DATA__", data))


if __name__ == "__main__":
    main()
