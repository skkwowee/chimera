"""Personal replay drill for a living C4 carrier outside plant zones.

Fit only groveview site and access. All clocks after a recent T kill.
Export friendly route lengths and roles, public counts and clock, two
plant probabilities and an outcome revealed separately. Never write
opponent locations, identities, weapons, health, or future poses.
Each list takes its first qualifying clock per round. Lists overlap.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit
from groveview16 import design, targets
from history16 import OUT, development
from leanwarn16 import bounds

MODES = ["After a trade", "All calls", "Crossed 60% with allies"]


def page():
    path = Path(__file__).with_name("prismcall16.html")
    source = path.read_text()
    top = (
        source[: source.index("<option")]
        .replace("Who meets whom?", "The C4 route")
        .replace("SPECTATOR REVIEW", "CARRIER REVIEW")
    )
    nav = "".join(f'<option value="{i}">{title}</option>' for i, title in enumerate(MODES))
    nav += source[source.index("</select>") : source.index('<h2 id="question"')]
    return (
        top
        + nav
        + """
<h2 id="question">Can your team finish a plant within 15 seconds?</h2>
<p id="readout"></p>
<style>
#squad{display:grid;gap:8px}
.lane{display:grid;grid-template-columns:62px minmax(80px,1fr) 52px;align-items:center;gap:7px}
.lane span:last-child{text-align:right;color:#abc7d5}.lane div{height:9px;background:#354957;border-radius:4px}
.lane i{height:9px;display:block;background:#a0e7c5;border-radius:4px}
#squad .self i{background:#efba73}#squad .self{color:#efba73}
#frame{width:100%;accent-color:#a0e7c5}#route{min-width:0}aside{min-width:0}
#estimate{font-size:1.5rem}#step{min-height:45px}#outcome{font-size:.87rem}
</style>
<section>
<article id="route"><div class="row"><strong>Friendly routes</strong><span id="elapsed"></span></div>
<p>Shorter bars are nearer to your current closest site. Numbers show route units.</p>
<div id="squad"></div>
<p id="step"></p>
<input id="frame" type="range" min="0" max="4" value="4" aria-label="Seconds before pause in half-second steps">
<div class="row"><small>2s AGO</small><small>PAUSE</small></div></article>
<aside class="notes"><article><small>FORECAST AT PAUSE</small>
<div id="estimate"></div><p id="base"></p>
<p id="ally"></p></article><article><strong>Review the approach</strong>
<p id="check"></p><p>Compare the gap to the nearest teammate with the time left.
Who could cover the plant if you arrived now?</p></article></aside>
</section>
<footer><button id="reveal">Reveal result</button><div id="result" aria-live="polite"></div></footer>
<p id="outcome"></p>
<p>Offline review using friendly telemetry and public information. The displayed roster includes
only teammates alive at pause. The slider moves their earlier routes to the same site.
Route lengths use approximate site footprints and straight distance when navigation fails.</p>
<p>Each list starts at the first qualifying 60% call per round after a T gun kill in the last five seconds.
The carrier is outside a plant zone. Lists overlap. Either site counts.
Comparing two forecasts does not tell us what would have happened if you moved differently.</p>
</main>
<script>
const [cases,answers,groups]=__DATA__,el=id=>document.getElementById(id),pct=v=>(100*v).toFixed(1)+'%';
let at=0,list=[];
function draw(){
  const c=cases[list[at]],f=+el('frame').value;
  el('elapsed').textContent=f===4?'Pause':((f-4)/2).toFixed(1)+'s';
  el('squad').replaceChildren();
  for(const player of c.slots){
    const v=player.dist[f],row=document.createElement('div');
    row.className='lane'+(player.self?' self':'');
    const label=player.self?'You':player.name;
    row.innerHTML='<span>'+label+'</span><div><i style="width:'+
      Math.max(1,100*v/c.max)+'%"></i></div><span>'+v+'</span>';
    el('squad').append(row)
  }
  const a=c.slots[0].dist;
  el('step').textContent='Your route was '+a[f]+' units. '+
    (a[f]===a[4]?'':Math.abs(a[f]-a[4])+' units '+(a[f]>a[4]?'closer':'farther')+' at pause.');
}
function render(){
 const c=cases[list[at]],g=groups[+el('mode').value];
 el('count').textContent=(at+1)+' / '+list.length;el('result').textContent='';
 el('meta').textContent=c.meta;el('match').textContent=c.match;el('readout').textContent=c.play;
 el('estimate').textContent=pct(c.p)+' with ally routes';
 el('base').textContent=pct(c.base)+' before including ally routes';
 el('ally').textContent=c.close+' other teammates within 600 route units of your nearer site.';
 el('check').textContent=c.ahead?'A teammate is over 150 units ahead of you. Watch whether that lead holds.':
   'No teammate is over 150 units ahead. Check who could arrive with you.';
 el('outcome').textContent=g.hits+' of '+g.n+' calls landed in this list. Median lead on hits was '+
    g.median.toFixed(1)+' seconds.';
 el('frame').value=4;draw();
}
el('frame').oninput=draw;
function reset(){list=cases.map((_,i)=>i).filter(i=>
    cases[i].mode===+el('mode').value&&(!el('miss').checked||!answers[i].ok));at=0;render()}
el('mode').onchange=el('miss').onchange=reset;
el('prev').onclick=()=>{at=(at+list.length-1)%list.length;render()};
el('next').onclick=()=>{at=(at+1)%list.length;render()};
el('reveal').onclick=()=>{el('result').textContent=answers[list[at]].desc};
reset();
</script></html>"""
    )


def main():
    d, h = development()[:2]
    t, x, models = design(d, h)
    y = targets(d, t)
    r = t["r"]
    pred = fit(d, r, x, np.column_stack(list(y.values())), {k: models[k] for k in ["site", "access"]})
    p = pred["access"][:, 0]
    base = pred["site"][:, 0]
    with np.load(OUT / "radargrid-local.npz") as f:
        route = f["dist"][r, t["site"], :, :5, 0]
    np.testing.assert_allclose(route[np.arange(len(r)), -1, t["c"]], t["dist"])
    cards = []
    answers = []
    rows = []
    for mode, cond in enumerate([t["active_trade"], r >= 0, base < 0.6]):
        scope = cond & ~t["zone"]
        pick = np.flatnonzero(scope & (p >= 0.6))
        ids = pick[np.unique(t["seq"][pick], return_index=True)[1]]
        labels = y["plant"][ids]
        lo, hi = bounds(labels, d.series.to_numpy()[r[ids]])
        delay = t["delay"][ids][labels]
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(t["seq"][scope])),
                n=len(ids),
                hits=int(labels.sum()),
                false=int((~labels).sum()),
                forecast=float(p[ids].mean()),
                rate=float(labels.mean()),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(delay)),
                lead5=int((delay >= 5).sum()),
                won=int(y["win"][ids].sum()),
            )
        )
        assert 0 < labels.sum() < len(ids)
        for i in ids[np.argsort(-p[ids], kind="stable")]:
            f = d.iloc[r[i]]
            who = t["c"][i]
            slots = [
                dict(name=f"T{j + 1}", self=bool(j == who), dist=np.rint(route[i, :, j]).astype(int).tolist())
                for j in np.flatnonzero(t["live"][i])
            ]
            slots.sort(key=lambda s: not s["self"])
            title = "You" if who == t["j"][i] else f"T{t['j'][i] + 1}"
            verb = "traded" if t["active_trade"][i] else "got a kill"
            cards.append(
                dict(
                    mode=mode,
                    slots=slots,
                    p=float(p[i]),
                    base=float(base[i]),
                    max=max(600, max(max(s["dist"]) for s in slots)),
                    match=" vs ".join(s.upper() for s in f.pair.split("|")),
                    meta=f"{f['map'].title()} · Round {f['round']} · {f.seconds:.0f}s after freeze · "
                    f"{t['count'][i]} T vs {t['foe'][i]} CT",
                    play=f"You carry C4 as T{who + 1}. {title} {verb} {t['since'][i] / 64:.2f}s ago.",
                    close=int(t["same"][i]),
                    ahead=bool(t["ahead"][i]),
                )
            )
            lag = t["delay"][i]
            desc = f"Plant +{lag:.2f}s" if np.isfinite(lag) else "No plant"
            answers.append(dict(ok=bool(y["plant"][i]), desc=f"{desc} · {'T' if f.win else 'CT'} won"))
            if mode == 0 and r[i] in (23100, 986):
                print(cards[-1], answers[-1])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "grovedeck.csv", index=False, float_format="%.8f")
    payload = json.dumps([cards, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "grove.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
