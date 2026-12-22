"""Zoisite. Offline spectator review of the first gun kill and trade."""

import json

import numpy as np
from history16 import development
from zoisitearm16 import shots
from zoisitecalls16 import OUT, lists

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Zoisite · After the opening burst</title><style>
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
<p>Pause 0.5 s after injury. Can you name the first casualty, the killer and the teammate who trades?</p>
<nav><select id=mode aria-label="Review question"></select><label><input id=miss type=checkbox> Misses</label></nav>
<p id=rate></p>
<section><small id=meta></small><h1 id=call></h1><p id=note></p>
<p id=team></p><small id=odds></small>
<label>Compare <select id=metric>
<option value=3>Fire in 0.5 s</option><option value=2>Trade in 2 s</option></select></label>
<p id=legend></p>
<div id=players></div></section>
<nav><button id=prev>Previous</button><span id=num></span><button id=next>Next</button>
<button id=show>Reveal</button></nav>
<p id=answer aria-live=polite></p>
<details><summary>What counts as a hit?</summary>
<p>The named gun kill must be the first death after this pause, breaking simultaneous deaths by victim slot.
The named ally must kill that shooter with a gun on a later tick. Both events must happen within two
seconds of the pause or before the round ends. The responder can still die.</p>
<p>Quiet filters for helpers without a shot in the prior half second or estimated current sight of
the named shooter. Locked requires a loaded initial attacker with an estimated delay above eight ticks.
The first item is the weapon at injury. An arrow shows a change by the pause.
A switch or missed event can invalidate the estimate. Shot means gunfire within half a second.
The initiating attacker and the player predicted to kill first can differ.
One call per round in each list. Compare the chance of the exact pair with the smaller chance of
a trade by any eligible helper, then the specific teammate. Both models project travel over nine positions.
Aged forecasts use the original weapon and count down its delay.
Fresh forecasts use the current gun, ammo, recoil and remaining attack timer.
A shot here is any later weapon discharge in the next half second.
Open line measures the weight of projected positions with a clear line through the map and smoke.
A player may face away or be flashed.
Swing is the change in the wounded team’s player differential over the next two seconds.
A surviving reply is a trade followed by survival to that deadline or round end.
Return probabilities require the first shooter to die. Round estimates refer to the wounded side.</p>
<p>All ten players’ replay data are used, including opposing positions, motion and estimated
sight lines. Simulated sound and sight are uncertain. These are spectator review questions only.
Do not use them for live player advice. Check misses and the time available before the first death.</p></details>
<script>
const data=__DATA__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%'
let list=[],at=0
const titles=['Trade','Quiet helper','Locked attacker']
data.forEach((g,i)=>el('mode').add(new Option(titles[i]+' · '+pct(g.cut),i)))
function draw(){
 const c=list[at]
 el('meta').textContent=c.meta
 el('call').textContent=c.name+' kills '+c.victim+' · '+c.helper+' trades · '+pct(c.p)
 el('note').textContent='First pair '+pct(c.first)+' · any reply '+pct(c.mass)
 +' · '+c.helper+' replies '+pct(c.p)+' · aged timers '+pct(c.ref)
 el('team').textContent=c.info
 el('odds').textContent=c.side+' win · material and sites '+pct(c.base)+' · projected counts '+pct(c.team)
 el('players').replaceChildren()
 const metric=+el('metric').value
 el('legend').textContent=metric===3?'Fresh chance of firing · reference uses aged timers.'
 :'Chance of trading the first casualty across all possible openings.'
 c.friends.forEach(row=>{
 const [name,flags]=row,p=row[metric]
 const div=document.createElement('div');div.className='row'
 div.innerHTML='<span></span><small></small><span></span><div class=bar><i></i></div>'
 div.children[0].textContent=name;div.children[1].textContent=flags;div.children[2].textContent=pct(p)
 if(metric===3)div.children[1].textContent+=' · Aged '+pct(row[4])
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
 node.append(hint)
})}
reset()
</script></html>"""


def name(a):
    return ("T" if a < 5 else "CT") + str(a % 5 + 1)


def main():
    d = development()[0]
    result = []
    for g in lists():
        z, k, c, ix, v, a, p, q, good = [
            g[lbl] for lbl in ("z", "name", "cut", "i", "v", "j", "pred", "base", "correct")
        ]
        rows = []
        marks = set()
        nextshot = shots(z)
        for pos in np.argsort(-p):
            j = ix[pos]
            actor = a[pos]
            target = v[pos]
            helper = g["k"][pos]
            entry = d.iloc[z["r"][j]]
            x = z["data"][j]
            meta = f"{entry['map'].title()} · R{entry['round']} · Tick {z['tick'][j] + 32} · {name(z['v'][j])} wounded"
            roster = []
            for h in np.flatnonzero(z["ten_live"][j]):
                turn = abs(np.degrees(np.arctan2(x[h, 19], x[h, 20])))
                tags = [str(int(x[h, 0])) + " HP", str(round(turn)) + "° turn"]
                if z["match"][j]:
                    old = str(z["old_gun"][j, h]) or "Unknown"
                    new = str(z["gun"][j, h]) or "Unknown"
                    tags.append(f"{old} → {new}" if old != new else new)
                    if z["loaded"][j, h]:
                        tags.append(f"Delay {z['wait'][j, h] / 64:.2f} s · {int(x[h, 3])} rounds")
                    else:
                        tags.append("No loaded gun recorded")
                else:
                    tags.append("Weapon record missing")
                if z["fire"][j, h]:
                    tags.append("Fired")

                if z["sounds"][j, h, 0].any():
                    tags.append("Step cue")
                if z["sounds"][j, h, 1].any():
                    tags.append("Gun cue")
                tags.append(f"First loss {z['risk'][j, h]:.0%} · Surviving reply {z['safe'][j, h]:.1%}")
                roster.append(
                    [
                        name(h),
                        " · ".join(tags),
                        float(z["trader"][j, h]),
                        float(z["shot"][j, h]),
                        float(z["cmp"][j, h]),
                        int(nextshot[j, h]),
                    ]
                )

            def view(i, b, j=j, z=z):
                edge = z["edge"][j, i, b % 5]
                label = "possible sight" if edge[13] else "no estimated sight"
                return f"{name(i)} toward {name(b)} · {label}"

            source = z["ten_k"][j]
            info = "Initial attacker " + name(source) + " · " + view(actor, target) + " · " + view(helper, actor)
            static = z["static"][j, helper, actor]
            moving = z["moving"][j, helper, actor]
            info += f" · Open line from {name(helper)} to {name(actor)} {static:.0%} now, {moving:.0%} projected"
            if g["changed"][pos]:
                info += " · Different selection with aged timers"
            down, flat, up = z["swing"][j]
            info += f" · Wounded side swing {down:.0%} worse, {flat:.0%} level, {up:.0%} better"
            events = []
            for h in np.flatnonzero(z["ten_death"][j] <= 128):
                dt = z["ten_death"][j, h]
                candidates = np.flatnonzero((z["frag"][j, :, h % 5] == dt) & (np.arange(10) // 5 != h // 5))
                record = f"{name(candidates[0])} killed {name(h)}" if len(candidates) else f"{name(h)} fell"
                events.append((dt, h, f"{record} +{dt / 64:.3f} s"))
            answer = [e[2] for e in sorted(events)] or ["No deaths by deadline"]
            side = ("T", "CT")[int(z["side"][j])]
            answer.append(side + (" won" if z["win"][j] else " lost"))
            for who in dict.fromkeys([source, helper]):
                dt = nextshot[j, who]
                answer.append(
                    name(who) + (f" next fired +{dt / 64:.3f} s" if dt <= 128 else " no later shot in window")
                )
            case = dict(
                meta=meta,
                name=name(actor),
                victim=name(target),
                p=float(p[pos]),
                ref=float(q[pos]),
                first=float(g["first"][pos]),
                mass=float(g["mass"][pos]),
                helper=name(helper),
                ok=bool(good[pos]),
                side=side,
                team=float(z["context"][j]),
                base=float(z["direct"][j]),
                info=info,
                friends=roster,
                result=" · ".join(answer),
            )
            if case["ok"] not in marks or (g["changed"][pos] and good[pos]):
                marks.add(case["ok"])
                print(k, {key: u for key, u in case.items() if key != "friends"}, roster, flush=True)
            rows.append(case)
        assert len(marks) == 2
        result.append(
            dict(cut=c, rows=rows, avg=float(np.mean([a["p"] for a in rows])), hits=sum(a["ok"] for a in rows))
        )
    data = json.dumps(result, allow_nan=False, ensure_ascii=False).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local" / "zoisite.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(PAGE.replace("__DATA__", data))


if __name__ == "__main__":
    main()
