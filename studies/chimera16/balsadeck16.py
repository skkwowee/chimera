"""Balsa · replay the earliest five-on-five injury. Spectator only.

Show both teams. The spectator probability integrates over the first
casualty and later balance in Balsanet. Lists take the first eligible
5v5 pause in a round, then apply the threshold. No retry. Only a hit
in the named direction at the next death counts. Unknown attackers and
no casualty are misses. Other includes any pairing outside the initial
two in either direction. Helper can be any teammate of the injured
player who kills the original shooter. Lists can overlap.
"""

import json

import numpy as np
import pandas as pd
from balsabank16 import BANK, OFF
from balsascore16 import actual, scopes
from cedarview16 import events
from history16 import OUT, development
from refugegrid16 import read
from rotateroute16 import bootstrap
from scipy.spatial.distance import cdist
from tarndeck16 import role
from teakdeck16 import page as shell


def page():
    s = shell().replace("Through the smoke", "Who gets the next kill?")
    s = s.replace(
        "Will either player deal gun damage to the other in the next three seconds?",
        "Pause one eighth of a second after a hit, with all ten alive. Follow the rings around the original duel.",
    )
    s = s.replace("Two players, their movement, aim and smoke", "Ten players and their aim")
    s = s.replace("2 s earlier", "−0.625 s").replace("PAIR DAMAGE AT PAUSE", "NEXT KILL · WITHIN 2 S")
    s = s.replace("Dotted line joins players · Arrows show yaw", "Arrows show yaw · Dots join the initial pair")
    s = s.replace("FIRST CALLS PER ROUND", "FIRST 5v5 PER ROUND")
    s = s.replace("Reveal the next 3 s", "Reveal the next 2 s").replace("Compare similar aim", "Compare similar injury")
    s = s.replace(
        '<p id="error"></p>',
        """
<label><input type="checkbox" id="zoom"> Focus on the two players</label>
<p id="error"></p><div id="squad"></div>""",
    )
    s = s.replace(
        "</style>",
        """
#squad{display:grid;grid-template-columns:1fr 1fr;gap:5px 12px;font-size:13px}
#squad div{border-bottom:1px solid #365269;padding:3px 0}
</style>""",
    )
    s = (
        s[: s.index("<p>This spectator view")]
        + """
<p>For spectator replay only. The diagram includes unseen players and omits walls and height.
Select a frame to check HP and possible cues. Each actor’s shot probability is fixed at
the pause for the next two seconds. Eye marks estimated opposing sight with smoke and flash checks.
Gun and Step mark nearby sound proxies with no nearby friendly source in that bin.
Sound bins end at their frame and cover one eighth of a second.
The earliest frame displays sight only. Actual hearing and sight remain unknown.</p>
<p>Every list starts with the same earliest eligible 5v5 pause in each round.
Other duel means any kill outside the initial pair. A helper can be any teammate
of the injured player. Only the first death counts. No death within two seconds is
a miss. Comparisons match injury, health and distance in a different series.</p>
"""
        + s[s.index("<script>") :]
    )
    s = (
        s[: s.index("function draw()")]
        + """
function draw(){
 const f=+el('frame').value,c=cases[list[at]],zoom=el('zoom').checked;
 el('time').textContent=['−0.625 s','−0.375 s','−0.250 s','Hit','Pause'][f];
 const coord=zoom?c.close:c.wide;
 const a=coord[c.src][f],b=coord[c.dst][f];
 let svg='<path d="M'+a[0]+' '+a[1]+'L'+b[0]+' '+b[1]+'" stroke="#d2e3e8" stroke-dasharray="3 4"/>';
 let lines=[];
 for(const j of [0,5,1,6,2,7,3,8,4,9]){
   const unit=c.tags[j][f],col=colors[+(j>=5)];
   const cue=(f===0?['Eye']:['Eye','Gun','Step']).filter((_,v)=>unit[v+1]).join(' ');
   lines.push('<div style="color:'+col+'">'+c.names[j]+' · '+unit[0]+' HP · '+pct(c.fire[j])+
       ' shot<br><small>'+(cue||'—')+'</small></div>');
 }
 for(const j of c.order){
   const path=coord[j],[x,y,angle]=path[f],col=colors[+(j>=5)],pair=j===c.src||j===c.dst;
   svg+='<polyline points="'+path.slice(0,f+1).map(p=>p.slice(0,2).join(',')).join(' ')+
   '" fill="none" stroke="'+col+'" opacity=".55" stroke-width="3"/>';
   svg+='<g transform="translate('+x+' '+y+')" fill="'+col+'">';
   if(pair)svg+='<circle r="11" stroke="'+col+'" stroke-width="2" fill="#111d26"/>';
   svg+='<g transform="rotate('+angle+')"><circle r="5"/><path d="M4 -1H19V-4L27 0L19 4V1H4Z"/></g>';
   svg+='<text x="0" y="-15" text-anchor="middle" font-size="13" font-weight="bold" stroke="#111d26"'+
     ' stroke-width="3" paint-order="stroke">'+c.names[j]+'</text></g>';
 }
 el('squad').innerHTML=lines.join('');el('field').innerHTML=svg;
 el('error').textContent=zoom?'Duel crop · Players may be offscreen':'All ten players · Gold T and blue CT';
}
el('zoom').onchange=draw;
function render(){
 const c=cases[list[at]],g=groups[c.mode];
 el('out').textContent='';el('count').textContent=(at+1)+' / '+list.length;
 el('match').textContent=c.match;el('meta').textContent=c.meta;
 el('t').textContent=c.t;el('ct').textContent=c.ct;
 el('stat').textContent=pct(c.p);el('prior').textContent=c.call;
 el('smoke').textContent=c.hit;el('note').textContent=c.note;el('call').textContent=c.value;
 el('risk').textContent=g.hits+' of '+g.n+' hit, '+g.false+' missed. Mean forecast '+pct(g.mean)+
 '. Median lead on hits '+g.median.toFixed(2)+' s. '+g.half+' hits had over half a second of warning.';
 """
        + s[s.index("el('compare').textContent") :]
    )
    return s


def main():
    d = development()[0]
    z = read()
    _, fall, killer, _ = events(d, z)
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(OUT / "balsascore-local.npz") as f:
        y = dict(f)
    np.testing.assert_array_equal(t["e"], y["e"])
    ids = scopes(t)["first5"]
    truth = actual(t)
    loc = np.arange(len(t["e"]))
    i, j = t["i"] % 5, t["j"] % 5

    def group(p):
        v = p["pair"][:, :50].reshape(-1, 10, 5)
        forward = v[loc, j, i]
        back = v[loc, 5 + i, j]
        helper = v[loc, 5 + i, :].sum(1) - back
        other = v.sum((1, 2)) - forward - back
        return [forward, back, helper, other]

    probs = group(y)
    observed = group(truth)
    assert np.all(t["live"][ids])
    cases, answers, rows = [], [], []
    modes = [
        ("Shooter finishes · 50%", 0.50),
        ("Victim answers · 25%", 0.25),
        ("Teammate answers · 10%", 0.10),
        ("Other duel · 25%", 0.25),
    ]
    for m, (name, cut) in enumerate(modes):
        p = probs[m]
        good = observed[m] > 0
        take = ids[p[ids] >= cut]
        take = take[np.argsort(-p[take], kind="stable")]
        r = t["r"][take]
        lag = t["delay"][take[good[take]]]
        stats = bootstrap(d, r)(good[take].astype(float))
        rows.append(
            dict(
                mode=name,
                n=len(take),
                eligible=len(ids),
                hits=len(lag),
                false=len(take) - len(lag),
                mean=float(p[take].mean()),
                rate=float(good[take].mean()),
                low=float(stats["low"]),
                high=float(stats["high"]),
                median=float(np.median(lag) / 64),
                half=int((lag > 32).sum()),
                one=int((lag > 64).sum()),
            )
        )
        ep = t["e"][take]
        x = z["x"][ep, z["off"].searchsorted(8)]
        src = x[np.arange(len(x)), t["i"][take]]
        dst = x[np.arange(len(x)), t["j"][take]]
        design = np.c_[
            src[:, 5] / 50,
            dst[:, 5] / 50,
            np.linalg.norm(src[:, :3] - dst[:, :3], axis=1) / 700,
            z["dmg"][ep] / 50,
            t["side"][take],
            src[:, 7] / 4000,
            dst[:, 7] / 4000,
        ]
        cost = cdist(design, design)
        series = d.series.to_numpy()[r]
        cost[series[:, None] == series] = np.inf
        neighbor = cost.argmin(1)
        assert (series != series[neighbor]).all()
        near = neighbor + len(cases)
        printed = set()
        for b, other in zip(take, near, strict=True):
            e = t["e"][b]
            s = t["r"][b]
            entry = d.iloc[s]
            a, v = int(t["i"][b]), int(t["j"][b])
            who, foe = role(a), role(v)
            ally = "T" if v < 5 else "CT"
            order = [k for k in range(10) if k not in (a, v)] + [a, v]
            pose = z["x"][e, z["off"].searchsorted(OFF)].transpose(1, 0, 2)
            assert (pose[:, :, 5] > 0).all()
            rank = t["sort"][b].argsort()
            sound = t["sound"][b, rank].reshape(10, 2, 5)
            view = t["sight"][b, rank].reshape(10, 5, -1)[:, :, 0] > 0
            tags = np.stack([pose[:, :, 5], view, sound[:, 1], sound[:, 0]], -1).astype(int).tolist()
            call = [
                f"{who} kills {foe}",
                f"{foe} kills {who}",
                f"A teammate of {foe} kills {who}",
                "The kill involves a third player",
            ][m]
            lag0 = t["lag"][b, rank]
            out = []
            for q in t["sort"][b, np.argsort(t["lag"][b], kind="stable")]:
                if lag0[q] == 999:
                    continue
                idx = killer[s, q]
                assert fall[s, q] == lag0[q] + t["clock"][b]
                text = f"{role(q)} falls"
                if idx >= 0 and idx != q:
                    text += f" to {role(idx)}"
                out.append(f"+{lag0[q] / 64:.2f}s {text}")
            if not out:
                out.append("No casualty within the window")
            out.append("T won the round" if entry.win else "CT won the round")
            answers.append(dict(ok=bool(good[b]), text=" · ".join(out)))
            end = y["end"][b]
            value = f"{ally} round win · {y['win'][b]:.1%} using sequence, {y['roster'][b]:.1%} using roster."
            seconds = (t["clock"][b] - z["start"][e]) / 64
            cases.append(
                dict(
                    mode=m,
                    near=int(other),
                    match=" vs ".join(entry.pair.upper().split("|")),
                    meta=f"{entry['map'].title()} · Round {entry['round']} · {seconds:.2f}s after freeze",
                    p=float(p[b]),
                    hit=f"{who} hit {foe} for {z['dmg'][e]} HP",
                    call=call,
                    t=role(min(a, v)),
                    ct=role(max(a, v)),
                    names=[role(k) for k in range(10)],
                    src=a,
                    dst=v,
                    order=order,
                    wide=screen(pose, np.arange(10)),
                    close=screen(pose, [a, v]),
                    tags=tags,
                    fire=y["fire"][b, rank].tolist(),
                    value=value,
                    note=f"Next two seconds · {ally} loses more players {end[1]:.1%}, fewer {end[3]:.1%}, "
                    f"equal losses with deaths {end[2]:.1%}, nobody dies {end[0]:.1%}.",
                )
            )
            if good[b] not in printed or (good[b] and lag0.min() > 32 and "long" not in printed):
                printed.add(good[b])
                if good[b] and lag0.min() > 32:
                    printed.add("long")
                print(m, b, cases[-1]["match"], cases[-1]["meta"], call, p[b], value, answers[-1]["text"])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "balsadeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "balsa.html").write_text(page().replace("__DATA__", payload))


def screen(pose, slots):
    loc = pose[slots, :, :2].reshape(-1, 2)
    org = (loc.max(0) + loc.min(0)) / 2
    scale = min([402, 213] / np.ptp(loc, axis=0).clip(min=1))
    return (
        np.concatenate([(pose[:, :, :2] - org) * [scale, -scale] + [240, 143], -pose[:, :, 3, None]], axis=2)
        .round(1)
        .tolist()
    )


if __name__ == "__main__":
    main()
