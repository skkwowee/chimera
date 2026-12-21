"""Pair warning around a firearm kill. Offline development replay only.

Select every first quiet forecast >=30 percent per round. Include the
top 100 across all clocks to measure ranking separately from chronological
coverage. Both lists can overlap. All scores are frozen at the kill tick.
The selected pair's later movement and actual kills are revealed on
request. Absolute identities never enter the forecasts.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from estuaryrole16 import DIR, core
from history16 import OUT, development
from leanwarn16 import bounds, first
from reefdeck16 import name

LISTS = ["First alert · 30%", "Highest 100", "First alert · 45%"]


def load(t, d):
    meta = d.iloc[t["r"]]
    names = meta.series.astype(str) + "/" + meta.demo
    x = np.zeros((len(meta), 25, 2, 8), "f")
    for key, ids in meta.groupby(names.to_numpy()).indices.items():
        with np.load(DIR / (key.replace("/", "_") + ".npz")) as f:
            np.testing.assert_array_equal(f["r"], t["r"][ids])
            x[ids] = f["x"]
    return x


def pairs():
    d = development()[0]
    t = core()
    r = t["r"]
    frame = d.iloc[r]
    group = d.groupby(["series", "demo", "round"]).series.transform(lambda s: s.index.min()).to_numpy()[r]
    with np.load(OUT / "estuaryrole-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        labels = dict(f)
    with np.load(OUT / "estuaryrole-strict-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        prob = f["q_target"]
        static = f["q_static"][:, 2:6].sum(1)
    pos = load(t, d)
    # Quiet uses only the current line and past damage.
    quiet = ~t["prior"].any(1) & ~labels["visible"][:, 0].any(1)
    total = prob[:, 2:6].sum(1)
    select = [
        first(quiet & (total >= 0.3), group, t["tick"]),
        np.argsort(-total, kind="stable")[:100],
        first(quiet & (total >= 0.45), group, t["tick"]),
    ]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    log = log[
        (log[:, 2] >= 0) & (log[:, 3] >= 0) & (log[:, 4] == 1) & (log[:, 5] == 1) & (log[:, 2] // 5 != log[:, 3] // 5)
    ]
    cards = []
    answers = []
    rows = []

    def pack(x):
        return [[np.rint(p).astype(int).tolist() if p[4] > 0 else None for p in f] for f in x]

    for mode, ids in enumerate(select):
        times = labels["kill"][ids]
        valid = (times >= 64) & (times <= 192)
        early = times < 64
        lo, hi = bounds(valid, frame.series.to_numpy()[ids])
        rows.append(
            dict(
                task="alert",
                mode=LISTS[mode],
                n=len(ids),
                rounds=len(np.unique(group[ids])),
                eligible=len(np.unique(group)),
                hits=valid.sum(),
                false=(~valid).sum(),
                too_soon=early.sum(),
                no_kill=(times > 192).sum(),
                rate=valid.mean(),
                lo=lo,
                hi=hi,
                forecast=total[ids].mean(),
                median=np.median(times[valid]) / 64,
            )
        )
        for i in ids[np.argsort(-total[ids], kind="stable")]:
            f = frame.iloc[i]
            k, h, v = map(int, [t["s"][i], t["ally"][i], t["v"][i]])
            clock = t["clock"][i]
            frames = pack(t["x"][i][:, :, [0, 1, 2, 3, 5]])
            assert frames[-1][k] and frames[-1][h]
            xy = np.array([p[:2] for sample in frames for p in sample if p])
            center = (xy.max(0) + xy.min(0)) / 2
            zoom = (np.array([446, 256]) / np.ptp(xy, axis=0).clip(min=250)).min()
            cards.append(
                dict(
                    mode=mode,
                    match=" vs ".join(a.upper() for a in f.pair.split("|")),
                    meta=f"{f['map'].title()} · Round {f['round']} · {clock:.2f}s after freeze",
                    prob=float(total[i]),
                    static=float(static[i]),
                    trade=float(prob[i, [2, 4]].sum()),
                    a=k,
                    h=h,
                    v=v,
                    frames=frames,
                    box=[*center, zoom],
                    guard=[h, k],
                    cue=t["cues"][i, 1].astype(int).tolist(),
                )
            )
            dt = labels["kill"][i]
            ok = 64 <= dt <= 192
            reason = "In window" if ok else "Too soon" if dt < 64 else "No paired kill"
            detail = []
            for key, title in [("line", "Estimated line"), ("damage", "Damage")]:
                elapsed = labels[key][i]
                if elapsed <= 192:
                    detail.append(f"{title} +{elapsed / 64:.2f}s")
            lo0, hi0 = np.searchsorted(log[:, 0], [group[i], group[i] + 1])
            for _, tick, a, b, *_ in log[lo0:hi0]:
                lag = tick - t["tick"][i]
                if 0 < lag <= 192 and (a in [h, k] or b in [h, k]):
                    detail.append(f"{name(a)} killed {name(b)} +{lag / 64:.2f}s")
            detail.append(("T" if f.win else "CT") + " won")
            if r[i] in [29041, 8348, 22746, 17420, 21431]:
                print(mode, r[i], cards[-1]["match"], cards[-1]["meta"], total[i], reason, detail)
            after = pack(pos[i][:, :, [0, 1, 2, 3, 5]])
            answers.append(
                dict(
                    ok=bool(ok),
                    desc=" · ".join([reason, *detail]),
                    after=after,
                    line=labels["visible"][i].any(1).astype(int).tolist(),
                )
            )
    return cards, answers, pd.DataFrame(rows)


def html():
    root = Path(__file__).parent
    page = (root / "prismcall16.html").read_text()
    top = page[: page.index("<option")].replace("Who meets whom?", "The next three seconds")
    nav = "".join(f'<option value="{k}">{title}</option>' for k, title in enumerate(LISTS))
    nav += page[page.index("</select>") : page.index('<h2 id="question"')]
    body = (root / "reefdeck16.html").read_text()
    pane = body[: body.index('<p id="guard">')]
    pane = (
        pane.replace("Time since injury", "Time from kill")
        .replace('max="4"', 'max="6"')
        .replace('value="4"', 'value="6"')
    )
    pane += """
<p id="guard"></p><p>Green rings mark the pair. Check who is facing the opening and who else could intervene.</p>
</article></div>
<footer><button id="reveal">Reveal next three seconds</button><div id="result" aria-live="polite"></div></footer>
<article id="review" hidden>
<div class="row"><strong id="future"></strong><span id="status"></span></div>
<svg id="pair" viewBox="0 0 520 200" style="width:100%" aria-label="Tracked pair after the kill"></svg>
<label for="after">Pair replay · 0 to 3 seconds</label>
<input style="width:100%" id="after" type="range" min="0" max="24" step="1" value="0">
<p id="hp"></p>
</article>
<p>Offline spectator view. The score uses all available players at the kill tick. The second panel shows
only the tracked pair after the kill, in a separate view. A missing marker can mean death, round end
or a missing sample. The map omits walls, floors and smoke. Line estimates cannot confirm perception.</p>
<p>The target is a gun kill between the two players from 1 to 3 seconds later.
A faster kill counts as a miss. First alerts require no estimated line at the kill and no direct damage
between the pair in the preceding half second. Highest 100 ranks all cases, including repeats.</p>
</main>
"""
    draw = body[body.index("<script>") : body.index("function render()")]
    draw = draw.replace("'+'+(f/8)", "([-128,-64,-32,-16,-8,-1,0][f]/64)").replace("f===4", "f===6")
    draw = draw.replace("Injured player", "Opening victim")
    draw = draw.replace(
        " const ring=",
        """ const u=c.cue[pick];
 el('guard').textContent='Half second ending at kill · Shots '+u[0]+' · Step messages '+u[1]+
 ' · Hits dealt '+u[2]+' · Taken '+u[3];
 const ring=""",
    )
    draw += """
const pct=x=>(100*x).toFixed(1)+'%';
function replay(){
 const c=cases[list[at]],ans=answers[list[at]],i=+el('after').value,slots=[c.a,c.h];
 const positions=ans.after.flat().filter(Boolean);
 const limits=k=>[Math.min(...positions.map(p=>p[k])),Math.max(...positions.map(p=>p[k]))];
 const [l,r]=limits(0),[b,t]=limits(1),zoom=Math.min(450/Math.max(120,r-l),135/Math.max(120,t-b));
 const point=p=>[260+(p[0]-(l+r)/2)*zoom,100-(p[1]-(b+t)/2)*zoom];
 let svg='',detail=[];
 slots.forEach((slot,k)=>{
    const color=slot<5?'#efba73':'#8ecbff',p=ans.after[i][k],name=nameOf(slot);
    const trail=ans.after.slice(0,i+1).map(s=>s[k]).filter(Boolean).map(point).join(' ');
    svg+='<polyline points="'+trail+'" stroke="'+color+'" stroke-width="3" opacity=".5" fill="none"/>';
    detail.push(name+(p?' · '+p[4]+' HP':' · No live sample'));
    if(!p)return;
    const [x,y]=point(p),a=p[3]*Math.PI/180;
    svg+='<g transform="translate('+x+' '+y+')"><line x2="'+27*Math.cos(a)+'" '+
      'y2="'+(-27*Math.sin(a))+'" stroke="'+color+'" stroke-width="2"/><circle r="14" fill="'+color+'"/>'+
      '<text y="4" text-anchor="middle">'+name+'</text></g>';
 });
 el('pair').innerHTML=svg;
 el('hp').textContent=detail.join('   /   ');
 el('future').textContent='+'+(i/8).toFixed(3)+'s';
 el('status').textContent=ans.after[i].every(Boolean)?
    (ans.line[i]?'Possible line':'No line estimated'):'Pair unavailable';
}
function render(){
 const c=cases[list[at]];
 pick=c.h;el('frame').value=6;el('count').textContent=(at+1)+' / '+list.length;
 el('review').hidden=true;el('pair').replaceChildren();el('hp').textContent='';
 el('result').textContent='';el('meta').textContent=c.meta;el('match').textContent=c.match;
 const a=nameOf(c.a),h=nameOf(c.h);
 el('question').textContent='Will '+a+' and '+h+' have a gun kill between them 1–3 seconds from now?';
 el('readout').textContent='Pair '+pct(c.prob)+'   /   Static model '+pct(c.static);
 el('detail').textContent=a+' killed '+nameOf(c.v)+'. '+h+' trades '+pct(c.trade)+
    ' · '+a+' repeats '+pct(c.prob-c.trade);
 draw();
}
"""
    draw += body[body.index("el('frame').oninput") : body.index("el('reveal').onclick")]
    return (
        top
        + nav
        + pane
        + draw
        + """
el('after').oninput=replay;
el('reveal').onclick=()=>{
 el('result').textContent=answers[list[at]].desc;
 el('review').hidden=false;el('after').value=8;replay();
};
reset();
</script></html>"""
    )


def main():
    cards, answers, table = pairs()
    table.to_csv(OUT / "estuarydeck.csv", index=False)
    print(table.to_string(index=False))
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    payload = json.dumps([cards, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (dest / "estuary.html").write_text(html().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
