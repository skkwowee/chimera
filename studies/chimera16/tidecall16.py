"""Spectator exercise. Will two Ts and no CT be near the focus site at +5s?
Compare local forecasts at observed endpoints and in newly forming groups.
Only after selecting alerts, inspect future numbers and round results.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from commitjoint16 import data
from commitstrict16 import compare
from history16 import OUT, development
from leanwarn16 import bounds, first
from tidepace16 import path
from tideroster16 import STACK, L, R
from tideroster16 import path as roster


def main():
    d = development()[0]
    g, t = data()
    r = t["r"]
    with np.load(path("strict")) as z:
        np.testing.assert_array_equal(z["r"], r)
        b = z["half"]
        a = z["base"]
        y = z["y"]
    with np.load(roster("strict")) as z:
        now = z["now"].reshape(-1, 2, 5).sum(2)
        prob = z["prob"]
    review(d, g, t, a, b, y, now, prob, "tide")


def review(d, g, t, a, b, y, now, prob, prefix):
    r = t["r"]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    ok = STACK[y]
    moving = ~STACK[now @ [6, 1]]
    score = b @ STACK
    plain = a @ STACK
    rows = []
    cards = []
    answers = []
    for name, mask in dict(
        observed=t["after"] >= 0, forming=moving, first=first(moving, rd, sec), early=sec <= 50
    ).items():
        ids = np.arange(len(r))[mask]
        w = np.full(len(ids), 1 / len(ids))
        for key, F in dict(count=np.eye(36), stack=STACK[:, None]).items():

            def loss(p, ids=ids, F=F):
                return (((p[ids] - np.eye(36)[y[ids]]) @ F) ** 2).sum(1)

            old, new = loss(a), loss(b)
            rows.append(
                dict(
                    task=key,
                    scope=name,
                    n=len(ids),
                    base=w @ old,
                    score=w @ new,
                    gain=w @ (old - new),
                    **compare(d.iloc[r[ids]], old - new, w),
                )
            )
    for mode, cut in enumerate([0.2, 0.4]):
        ids = first(moving & (score >= cut), rd, sec)
        lo, hi = bounds(ok[ids], d.series.to_numpy()[r[ids]])
        rows.append(
            dict(
                task="alert",
                scope="forming",
                cut=cut,
                eligible=np.unique(rd[moving]).size,
                n=len(ids),
                hits=ok[ids].sum(),
                false=(~ok[ids]).sum(),
                forecast=score[ids].mean(),
                actual=ok[ids].mean(),
                lo=lo,
                hi=hi,
                base_forecast=plain[ids].mean(),
                missing=t["missing"][ids].sum(),
            )
        )
        for k in ids[np.argsort(-score[ids], kind="stable")]:
            f = d.iloc[r[k]]

            def individual(j, k=k):
                if not g["live"][k, j]:
                    return "out"
                return f"{round(100 * prob[k, j])}%"

            cards.append(
                dict(
                    mode=mode,
                    match=" vs ".join(s.upper() for s in f.pair.split("|")),
                    meta=f"{f['map'].title()} · Round {f['round']} · {int(sec[k])}s after freeze"
                    f" · Site region {int(t['site'][k]) + 1}",
                    forecast=float(score[k]),
                    current=now[k].tolist(),
                    slots=[individual(j) for j in range(10)],
                )
            )
            result = f"{L[y[k]]} T and {R[y[k]]} CT nearby" if t["after"][k] >= 0 else "No sampled endpoint"
            answers.append(dict(ok=bool(ok[k]), desc=result + " · " + ("T" if f.win else "CT") + " won"))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{prefix}call.csv", index=False)
    print(df.query("task=='alert'").dropna(axis=1).round(5).to_string(index=False))
    for hit in [True, False]:
        j = next(j for j, c in enumerate(cards) if c["mode"] == 1 and answers[j]["ok"] == hit)
        print(cards[j], answers[j])
    page = Path(__file__).with_name("prismcall16.html").read_text()
    head = page[: page.index("<option")].replace("Who meets whom?", "Site numbers")
    nav = (
        '<option value="0">20% threshold</option><option value="1">40% threshold</option>'
        + page[page.index("</select>") : page.index('<h2 id="question"')]
    )
    main = """<h2>Will at least two Ts and no CT be nearby in five seconds?</h2>
<p id="readout"></p><section id="cards"><article><small>CHANCE OF BEING ALIVE AND NEARBY</small>
<table><thead><tr><th>Side</th><th>1</th><th>2</th><th>3</th><th>4</th><th>5</th></tr></thead>
<tbody id="grid"></tbody></table></article></section>
<p id="step"></p><p>Which teammate is most likely to arrive or stay? Check the nearest defender’s
route in the replay. Proximity alone does not establish control of a crossing.</p>
<footer><button id="reveal">Reveal outcome</button><div id="result" aria-live="polite"></div></footer>
<p>Offline spectator view using both sides. The focus region is chosen from C4 travel and attacker positions.
Nearby means within 900 route units. The two lists can overlap and each takes the first call per round
before this formation exists. An absent five-second endpoint counts as a miss.</p>
</main><script>
const [cases,answers]=__DATA__,el=id=>document.getElementById(id);
let list=[],at=0;
function render(){
const c=cases[list[at]];
el('count').textContent=(at+1)+' / '+list.length;
el('meta').textContent=c.meta;el('match').textContent=c.match;el('result').textContent='';
el('readout').textContent='Five-second formation forecast · '+(100*c.forecast).toFixed(1)+'%';
el('step').textContent='Nearby now · '+c.current[0]+' T and '+c.current[1]+' CT';
el('grid').innerHTML=['T','CT'].map((s,j)=>'<tr><th>'+s+'</th>'+
c.slots.slice(j*5,j*5+5).map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('');
}
"""
    tail = (
        page[page.index("function reset") : page.index("el('reveal').onclick")]
        + """el('reveal').onclick=()=>{
el('result').textContent=answers[list[at]].desc};
reset();</script></html>"""
    )
    value = json.dumps([cards, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / f"{prefix}.html").write_text((head + nav + main + tail).replace("__DATA__", value))


if __name__ == "__main__":
    main()
