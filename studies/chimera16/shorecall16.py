"""Personal replay exercise. No spectator inputs or step source details.
All lists use only quiet player-pauses. First crossing in each list is
independent. A fixed 10% and a stricter 20% cutoff expose the tradeoff.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from crestview16 import targets
from history16 import OUT, development
from leanwarn16 import bounds, first


def main():
    with np.load(OUT / "shoreview-local.npz") as f:
        t = dict(f)
    d = development()[0]
    r, i = t["r"], t["i"]
    unit = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] * 10 + i
    sec = d.seconds.to_numpy()[r]
    lag = targets(t)["hurt"]
    y = (lag > 0) & (lag <= 128)
    q = t["quiet"]
    cards, answers, rows = [], [], []
    for key in ["clock", "raw", "radar", "discount"]:
        p = t["hurt_" + key]
        for mode, cut in enumerate([0.10, 0.20]):
            u = first(q & (p >= cut), unit, sec)
            yes = u[y[u]]
            lo, hi = bounds(y[u], d.series.to_numpy()[r[u]])
            rows.append(
                dict(
                    model=key,
                    threshold=cut,
                    n=len(u),
                    eligible=len(np.unique(unit[q])),
                    hits=len(yes),
                    false=len(u) - len(yes),
                    actual=y[u].mean(),
                    forecast=p[u].mean(),
                    low=lo,
                    high=hi,
                    lead=(lag[yes] >= 64).sum(),
                    median=np.median(lag[yes]) / 64,
                )
            )
            if key != "discount":
                continue
            for j in u[np.argsort(-p[u], kind="stable")]:
                a = d.iloc[r[j]]
                who = ("CT" if i[j] >= 5 else "T") + str(1 + i[j] % 5)
                cards.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(s.upper() for s in a.pair.split("|")),
                        meta=f"{a['map'].title()} · Round {a['round']} · {int(sec[j])}s after freeze · {who}",
                        p=float(p[j]),
                        step=bool(t["step"][j]),
                        flash=bool(t["blind"][j]),
                        slow=bool(t["slow"][j]),
                    )
                )
                answers.append(
                    dict(
                        ok=bool(y[j]),
                        desc=f"Firearm damage after {lag[j] / 64:.2f}s"
                        if y[j]
                        else "No firearm damage in the next two seconds",
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "shorecall.csv", index=False)
    print(df.round(5).to_string(index=False))
    for hit in [True, False]:
        k = next(k for k, a in enumerate(answers) if a["ok"] == hit and cards[k]["step"] and cards[k]["mode"] == 1)
        print(cards[k], answers[k])
    page = Path(__file__).with_name("prismcall16.html").read_text()
    head = (
        page[: page.index("<option")]
        .replace("Who meets whom?", "Quiet moments")
        .replace("SPECTATOR REVIEW", "PERSONAL REVIEW")
    )
    nav = (
        '<option value="0">10% threshold</option><option value="1">20% threshold</option>'
        + page[page.index("</select>") : page.index('<h2 id="question"')]
    )
    main = """<h2>Will I take firearm damage within two seconds?</h2>
<p id="readout"></p><section class="notes"><article><small>LAST SECOND</small>
<h2 id="step"></h2><p id="flash"></p></article><article><small>REWIND YOUR CAMERA</small>
<p id="review"></p></article></section>
<footer><button id="reveal">Reveal outcome</button><div id="result" aria-live="polite"></div></footer>
<p>These quiet moments had no personal shot, HP loss or sampled opponent in view in the last second.
This offline forecast combines your state with team telemetry and possible step activity.
A recorded step includes friendly movement and cannot establish what you heard.</p>
<p>Each threshold selects the first qualifying pause per player per round. Lists overlap.
Most alerts are false alarms. Review the decision in your recording before judging the result.</p>
</main><script>
const [cases,answers]=__DATA__,el=id=>document.getElementById(id);
let list=[],at=0;
function render(){
const c=cases[list[at]];
el('count').textContent=(at+1)+' / '+list.length;
el('meta').textContent=c.meta;
el('match').textContent=c.match;
el('result').textContent='';
el('readout').textContent='Two-second risk · '+(100*c.p).toFixed(1)+'%';
el('step').textContent=c.step?'Possible step activity':'No steps recorded in range';
el('flash').textContent=c.flash?'Possible flash impairment':'No flash impairment estimated';
el('review').textContent=(c.step?'Could a teammate explain what you heard? ':'Check your movement and team fire. ')+
(c.flash?'How much cover did you have during the flash?'
:c.slow?'Which angle were you holding and who could support you?'
:'Where did you last have cover and who could follow your move?');
}
"""
    tail = (
        page[page.index("function reset") : page.index("el('reveal').onclick")]
        + """el('reveal').onclick=()=>{el('result').textContent=answers[list[at]].desc};
reset();</script></html>"""
    )
    payload = json.dumps([cards, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    local = OUT / "dueldesk_local"
    local.mkdir(exist_ok=True)
    (local / "shore.html").write_text((head + nav + main + tail).replace("__DATA__", payload))


if __name__ == "__main__":
    main()
