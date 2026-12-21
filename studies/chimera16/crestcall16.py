"""Offline self-review without a spectator grid or enemy state.

Only expose game labels, the player's own slot and flash state, an
anonymous potential step indicator and the personal risk estimate.
After reveal show only damage to self and its delay. All step sources
are pooled before inference. No source identity, bearing or location.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from crestview16 import targets
from history16 import OUT, development
from leanwarn16 import bounds, first


def main():
    with np.load(OUT / "crestview-local.npz") as f:
        t = dict(f)
    d = development()[0]
    r = t["r"]
    slot = t["i"]
    sec = d.seconds.to_numpy()[r]
    rd = 10 * d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] + slot
    quiet = ~(t["recent"] | t["hit"] | t["fired"])
    prob = t["hurt_clock"]
    lag = targets(t)["hurt"]
    y = (lag > 0) & (lag <= 128)
    cards, answers, rows = [], [], []
    for mode, mask in enumerate([quiet, quiet & t["new"]]):
        for cut in [0.06, 0.08, 0.1, 0.12, 0.15]:
            u = first(mask & (prob >= cut), rd, sec)
            yes = u[y[u]]
            lo, hi = bounds(y[u], d.series.to_numpy()[r[u]])
            rows.append(
                dict(
                    mode=mode,
                    cut=cut,
                    eligible=len(np.unique(rd[mask])),
                    n=len(u),
                    hit=len(yes),
                    miss=len(u) - len(yes),
                    pred=prob[u].mean(),
                    actual=y[u].mean(),
                    low=lo,
                    high=hi,
                    median=np.median(lag[yes]) / 64,
                    one=(lag[yes] >= 64).sum(),
                )
            )
            if cut != 0.1:
                continue
            for j in u[np.argsort(-prob[u], kind="stable")]:
                a = d.iloc[r[j]]
                who = ("T" if slot[j] < 5 else "CT") + str(1 + slot[j] % 5)
                step = (
                    "New in the last half-second"
                    if t["new"][j]
                    else "Within the last second"
                    if t["step"][j]
                    else "None recorded in range"
                )
                cards.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(s.upper() for s in a.pair.split("|")),
                        meta=f"{a['map'].title()} · Round {a['round']} · {int(sec[j])}s after freeze · {who}",
                        probability=float(prob[j]),
                        step=step,
                        flash=bool(t["blind"][j]),
                    )
                )
                answers.append(
                    dict(
                        ok=bool(y[j]),
                        desc=f"Damage after {lag[j] / 64:.2f}s" if y[j] else "No firearm damage within two seconds",
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "crestcall.csv", index=False)
    print(df.query("cut==.1").round(5).to_string(index=False))
    for good in [True, False]:
        j = next(i for i, c in enumerate(cards) if c["mode"] == 1 and answers[i]["ok"] == good)
        print(cards[j], answers[j])
    template = Path(__file__).with_name("prismcall16.html").read_text()
    head = template[: template.index("<main>")].replace("Who meets whom?", "Personal damage review")
    nav = template[template.index("<main>") : template.index("<h2")].replace("SPECTATOR REVIEW", "PERSONAL REVIEW")
    nav = (
        nav[: nav.index("<option")]
        + """<option value="0">Quiet pauses</option>
<option value="1">New step cue</option>"""
        + nav[nav.index("</select>") :]
    )
    main = """<h2>Will I take firearm damage in the next two seconds?</h2>
<p id="readout"></p><section class="notes"><article><small>ANONYMOUS STEP CUE</small><h2 id="step"></h2>
<p id="flash"></p></article><article><small>REVIEW FROM YOUR OWN CAMERA</small>
<p>What did you hear? Could a teammate account for it? Check your last cover and how long you stayed exposed.</p>
</article></section>
<footer><button id="reveal">Reveal outcome</button><div id="result" aria-live="polite"></div></footer>
<p>At these pauses the player had no sampled enemy in view, firearm release or HP loss in the last second.
The step indicator includes teammates. A recorded step inside its reported radius cannot establish hearing.</p>
<p>Each list uses its first estimate of at least 10% per player per round. Most alerts are false alarms.
Use the list for offline review. A cue alone cannot justify rotating.</p></main>
<script>
const [cases,answers]=__DATA__,el=id=>document.getElementById(id);
let list=[],at=0;
function render(){
 const c=cases[list[at]];
 el('count').textContent=(at+1)+' / '+list.length;
 el('result').textContent='';
 el('match').textContent=c.match;
 el('meta').textContent=c.meta;
 el('readout').textContent='Estimated risk · '+(100*c.probability).toFixed(1)+'%';
 el('step').textContent=c.step;
 el('flash').textContent=c.flash?'Possible flash impairment':'No flash impairment estimated';
}
"""
    footer = template[template.index("function reset") : template.index("el('reveal').onclick")]
    footer += """el('reveal').onclick=()=>{el('result').textContent=answers[list[at]].desc};
reset();</script></html>"""
    value = json.dumps([cards, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "crest.html").write_text((head + nav + main + footer).replace("__DATA__", value))


if __name__ == "__main__":
    main()
