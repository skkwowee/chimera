"""Smoke and crosshair review for offline spectators only.

Browse strict Teakcue alerts. Includes positions from both sides.
Each list uses the first qualifying clock per round and highest Fade
score at that clock. Quiet requires neither firing in the last two
seconds. The 18 to 20 second window is an exploratory timing check,
without a probability cutoff. A miss here means no damage between
the pair, including instances with fights against other opponents.
"""

import json

import numpy as np
import pandas as pd
from history16 import OUT, development
from rotateroute16 import bootstrap
from tarndeck16 import role
from zephyrview16 import angle, eye, gaze, torso


def page():
    return """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Through the smoke · Chimera 16</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:24px 4%;max-width:1040px;
background:#101820;color:#f1f4f6;font:16px/1.5 system-ui}
nav,.row,footer{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
header,article,section{margin:18px 0}h1{font-size:clamp(24px,4vw,38px);line-height:1.2;margin:10px 0}
small{color:#bad2df;font-size:12px;letter-spacing:.07em}p{color:#ccdae2;margin:9px 0}
strong,#out{color:#96e5c0}button,select{font:inherit;color:inherit;border:1px solid #456072;
padding:9px 12px;border-radius:8px;background:#203341;cursor:pointer;max-width:100%}
button:hover{background:#345167}button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #f4c278}
#reveal{background:#9fe9c8;color:#13202b;font-weight:bold}
section{display:grid;grid-template-columns:1.55fr 1fr;gap:16px}
article{background:#182631;padding:17px;border-radius:14px;min-width:0;margin:0}
#stat{font-weight:bold;font-size:36px;line-height:1.1;margin-top:10px}
svg,input[type=range]{display:block;width:100%;accent-color:#a0e8c4}
svg{background:#111d26;border-radius:10px;margin:8px auto}
.t{color:#f1ba6d}.c{color:#83ceff}hr{border:0;border-top:1px solid #39505d;margin:16px 0}
footer{justify-content:start}#out{margin:14px 0}#out:empty{margin:0}
@media(max-width:730px){section{grid-template-columns:1fr}article{padding:13px}body{padding-top:15px}}
</style>
<header><small>CHIMERA 16 &nbsp; / &nbsp; SPECTATOR ONLY &nbsp; / &nbsp; BOTH SIDES</small>
<h1>Through the smoke</h1>
<p>Will either player deal gun damage to the other in the next three seconds?</p></header>
<nav><select id="mode" aria-label="Review list"></select>
<label><input type="checkbox" id="miss"> False alarms</label>
<div class="row"><button id="prev" aria-label="Previous">←</button><span id="count"></span>
<button id="next" aria-label="Next">→</button></div></nav>
<section><article><b id="match"></b><p id="meta"></p>
<div class="row"><span id="t" class="t"></span><span class="c" id="ct"></span></div>
<svg viewBox="0 0 480 286" id="field" role="img" aria-label="Two players, their movement, aim and smoke"></svg>
<div class="row"><small>2 s earlier</small><b id="time"></b><small>Pause</small></div>
<input type="range" min="0" max="4" value="4" id="frame" aria-label="Replay frame">
<p id="error"></p>
<small>Overhead view · Dotted line joins players · Arrows show yaw</small>
</article><article><small>PAIR DAMAGE AT PAUSE</small>
<div id="stat"></div><p id="prior"></p><hr>
<strong id="smoke"></strong><p id="note"></p><p id="call"></p>
<hr><small>FIRST CALLS PER ROUND</small><p id="risk"></p></article></section>
<footer><button id="reveal">Reveal the next 3 s</button><button id="compare">Compare similar aim</button></footer>
<div id="out" aria-live="polite"></div>
<p>This spectator view shows both positions, including opponents the players may never have seen.
It assumes shared replay data. The diagram omits walls and height. The aim errors use 3D torso angles.
Smoke size is approximate. Its age cannot determine an exact clear time. The view test uses geometry,
scope and flash estimates. It cannot establish perception.</p>
<p>Quiet means neither player fired a gun in the last two seconds.
Each list keeps one pair at the first qualifying pause per round.
The 18–20 s list uses smoke age alone within quiet cases and was chosen after review.
Similar cases come from a different series. Times run from the pause at 64 ticks a second.</p>
<script>
const [cases,answers,groups]=__DATA__,el=id=>document.getElementById(id),
pct=v=>(100*v).toFixed(1)+'%',colors=['#f1ba6d','#83ceff'];
let list=[],at=0,origin=-1;
groups.forEach((g,i)=>el('mode').add(new Option(g.mode,i)));
function draw(){
 const f=+el('frame').value,c=cases[list[at]];
 el('time').textContent=f===4?'Pause':((f-4)/2).toFixed(1)+' s';
 let svg='';
 for(let x=40;x<480;x+=50)svg+='<path d="M'+x+' 0v286" stroke="#1d303d"/>';
 for(let y=15;y<280;y+=50)svg+='<path d="M0 '+y+'h480" stroke="#1d303d"/>';
 const [cx,cy,r]=c.smoke;
 if(c.age>=(4-f)/2)svg+='<circle cx="'+cx+'" cy="'+cy+'" r="'+r+
 '" fill="#adbfce" fill-opacity=".22" stroke="#9aabb9" stroke-dasharray="5 4"/>';
 const [a,b]=c.track;
 svg+='<path d="M'+a[f][0]+' '+a[f][1]+'L'+b[f][0]+' '+b[f][1]+'" stroke="#b7c6cd" stroke-dasharray="3 5"/>';
 c.track.forEach((path,j)=>{
   const [x,y,yaw]=path[f],col=colors[j];
   svg+='<polyline points="'+path.slice(0,f+1).map(p=>p.slice(0,2).join(',')).join(' ')+
   '" fill="none" stroke="'+col+'" opacity=".6" stroke-width="4"/>';
   svg+='<g transform="translate('+x+' '+y+') rotate('+yaw+')" fill="'+col+
   '"><circle r="6"/><path d="M4 -1H28V-5L39 0L28 5V1H4Z"/></g>';
 });
 el('field').innerHTML=svg;
 el('error').textContent=c.names.map((n,j)=>n+' aim error '+c.track[j][f][3]+'°').join(' · ');
}
function render(){
 const c=cases[list[at]],g=groups[c.mode];
 el('out').textContent='';el('count').textContent=(at+1)+' / '+list.length;
 el('match').textContent=c.match;el('meta').textContent=c.meta;
 ['t','ct'].forEach((id,j)=>el(id).textContent=c.names[j]+' · '+c.hp[j]+' HP');
 el('stat').textContent=pct(c.p);el('prior').textContent=pct(c.base)+' without the late smoke adjustment';
 el('smoke').textContent=c.owner+' smoke · '+c.age.toFixed(2)+' s old';
 el('note').textContent=c.note;el('call').textContent=c.call;
 el('risk').textContent=g.hits+' of '+g.n+' hit, '+g.false+' missed. Mean forecast '+pct(g.mean)+
 '. Median lead on hits '+g.median.toFixed(2)+' s. '+g.timely+' hits had at least one second of warning.';
 el('compare').textContent=origin<0?'Compare similar aim':'Return to original';
 el('frame').value=4;draw();
}
function reset(){origin=-1;at=0;list=cases.map((_,i)=>i).filter(i=>cases[i].mode===+el('mode').value&&
 (!el('miss').checked||!answers[i].ok));render()}
el('mode').onchange=el('miss').onchange=reset;
el('frame').oninput=draw;
el('prev').onclick=()=>{origin=-1;at=(at+list.length-1)%list.length;render()};
el('next').onclick=()=>{origin=-1;at=(at+1)%list.length;render()};
el('compare').onclick=()=>{let here=list[at],dest=origin<0?cases[here].near:origin,
 old=origin<0?here:-1;el('miss').checked=false;reset();origin=old;at=list.indexOf(dest);render()};
el('reveal').onclick=()=>{el('out').textContent=answers[list[at]].text};
reset();
</script></html>"""


def result(t, b):
    i, j = int(t["i"][b]), int(t["j"][b])
    events = []

    def at(dt, s):
        if dt <= 192:
            events.append((dt, f"+{dt / 64:.2f}s {s}"))

    for v, (src, dst) in enumerate(((i, j), (j, i))):
        at(t["times"][b, v], f"{role(src)} hits {role(dst)} for {t['damage'][b, v]} HP")
    for a in (i, j):
        k = int(t["killer"][b, a])
        cause = f" falls to {role(k)}" if k >= 0 and k != a else " dies"
        at(t["deaths"][b, a], role(a) + cause)
    at(t["other_hit"][b], "Gun damage in a different pairing")
    notes = [s for _, s in sorted(events)]
    if not t["hit"][b]:
        notes.insert(0, "No gun damage between these players")
    if t["remaining"][b] < 192:
        notes.append("Round ended early")
    notes.append("T won the round" if t["win"][b] else "CT won the round")
    return dict(ok=bool(t["hit"][b]), text=" · ".join(notes))


def main():
    from scipy.spatial.distance import cdist

    d, h = development()[:2]
    with np.load(OUT / "teakcue-local.npz") as f:
        t = dict(f)
    r = t["r"]
    np.testing.assert_array_equal(t["x"], h[r, -1])
    players = np.c_[t["i"], t["j"]]
    pose = h[r[:, None, None], np.arange(-5, 0)[None, None, :], players[:, :, None]]
    assert (pose[..., 5] > 0).all()
    p = pose.reshape(-1, 14)
    err = angle(gaze(p), torso(pose[:, ::-1].reshape(-1, 14)) - eye(p)).reshape(len(r), 2, 5)
    span = np.linalg.norm(pose[:, 0, -1, :3] - pose[:, 1, -1, :3], axis=1)
    g = d.iloc[r].groupby(["series", "demo", "round"]).ngroup().to_numpy()

    def choose(mask):
        k = np.flatnonzero(mask)
        ids = k[np.lexsort((t["j"][k], t["i"][k], -t["fade"][k], t["tick"][k], g[k]))]
        ids = ids[np.unique(g[ids], return_index=True)[1]]
        return ids[np.argsort(-t["fade"][ids], kind="stable")]

    cases, answers, rows = [], [], []
    quiet = ~t["fired"]
    age = t["age"]
    for mode, (name, keep, cut) in enumerate(
        [
            ("All pairs · 50%", age >= 0, 0.5),
            ("Quiet pairs · 50%", quiet, 0.5),
            ("Quiet · smoke 18–20 s", quiet & (age >= 18) & (age < 20), 0),
            ("Recent fire · 50%", ~quiet, 0.5),
        ]
    ):
        ids = choose(keep & (t["fade"] >= cut))
        if mode == 0:
            np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(t["alert"]))
        good = t["hit"][ids]
        delay = t["lead"][ids[good]]
        stat = bootstrap(d, r[ids])(good.astype(float))
        rows.append(
            dict(
                mode=name,
                n=len(ids),
                eligible=len(np.unique(g[keep])),
                hits=int(good.sum()),
                false=int((~good).sum()),
                mean=float(t["fade"][ids].mean()),
                rate=float(good.mean()),
                low=float(stat["low"]),
                high=float(stat["high"]),
                median=float(np.median(delay) / 64),
                timely=int((delay >= 64).sum()),
                clean=int(((delay >= 64) & (delay < t["other_hit"][ids[good]])).sum()),
            )
        )
        x = np.c_[err[ids, :, -1].clip(max=90) / 24, span[ids] / 600, pose[ids, :, -1, 5] / 100]
        cost = cdist(x, x)
        series = t["series"][ids]
        cost[series[:, None] == series] = np.inf
        neighbor = cost.argmin(1)
        assert (series != series[neighbor]).all()
        near = neighbor + len(cases)
        for b, other in zip(ids, near, strict=True):
            names = list(map(role, players[b]))
            pos = pose[b, :, :, :2]
            center = t["xyz"][b, :2]
            loc = np.vstack([pos.reshape(-1, 2), center - 144, center + 144])
            org = (loc.max(0) + loc.min(0)) / 2
            scale = min([384, 190] / np.ptp(loc, axis=0))

            def project(v, org=org, scale=scale):
                return (v - org) * [scale, -scale] + [240, 143]

            track = np.concatenate([project(pos), -pose[b, :, :, 3, None], err[b, :, :, None]], axis=2)
            line = " and ".join(n for n, allowed in zip(names, t["clear"][b], strict=True) if allowed)
            note = f"Smoke crosses a possible sightline for {line}. "
            note += ("Neither fired" if quiet[b] else "At least one fired") + " in the past two seconds."
            change = err[b, :, 2] - err[b, :, 4]
            call = "Aim over the last second · " + " · ".join(
                f"{n} {abs(v):.1f}° {'closer' if v >= 0 else 'farther'}" for n, v in zip(names, change, strict=True)
            )
            cases.append(
                dict(
                    mode=mode,
                    names=names,
                    near=int(other),
                    age=float(age[b]),
                    call=call,
                    owner="T" if t["owner"][b] == 2 else "CT",
                    track=track.round(1).tolist(),
                    note=note,
                    smoke=np.r_[project(center), 144 * scale].tolist(),
                    hp=pose[b, :, -1, 5].astype(int).tolist(),
                    match=" vs ".join(t["pair"][b].upper().split("|")),
                    meta=f"{t['map'][b].title()} · Round {t['round'][b]} · {t['seconds'][b]}s after freeze",
                    p=float(t["fade"][b]),
                    base=float(t["build"][b]),
                )
            )
            answers.append(result(t, b))
            if b in (134, 190, 768):
                print(b, mode, cases[-1]["match"], cases[-1]["meta"], age[b], call, answers[-1]["text"])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "teakdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "teak.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
