"""Which living player is most likely to die in the next five seconds?"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development
from latticekill16 import targets
from leanwarn16 import bounds, first
from pulsemask16 import path
from strandgrid16 import grid


def main():
    g = grid()
    t = targets()
    r = t["r"]
    d = development()[0].iloc[r]
    with np.load(path("strict")) as f:
        np.testing.assert_array_equal(r, f["r"])
        p = f["timed_risk"]
        q = f["matched_risk"]
        direct = f["direct_risk"]
    live = g["live"][r]
    sec = d.seconds.to_numpy()
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    labels = [side + str(i + 1) for side in ("T", "CT") for i in range(5)]
    top = p.argmax(1)
    rows, cards, answers = [], [], []
    for mode, mask, chosen in [(0, r >= 0, 0.5), (1, g["hidden"][r], 0.3)]:
        for cut in [0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]:
            u = first(mask & (p.max(1) >= cut), rd, sec)
            if len(u) < 10:
                continue
            k = top[u]
            dt = t["dead"][u, k]
            good = dt <= 320
            lo, hi = bounds(good, d.series.to_numpy()[u])
            rows.append(
                dict(
                    mode=mode,
                    cut=cut,
                    n=len(u),
                    eligible=len(np.unique(rd[mask])),
                    correct=good.sum(),
                    miss=(~good).sum(),
                    pred=p[u, k].mean(),
                    actual=good.mean(),
                    low=lo,
                    high=hi,
                    median=np.median(dt[good]) / 64,
                    one=((dt >= 64) & good).sum(),
                    two=((dt >= 128) & good).sum(),
                    direct=(t["dead"][u, direct[u].argmax(1)] <= 320).sum(),
                )
            )
            if cut != chosen:
                continue
            for i in u[np.argsort(-p[u, k], kind="stable")]:
                row = d.iloc[i]
                j = top[i]
                cards.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(s.upper() for s in row.pair.split("|")),
                        map=row["map"].title(),
                        rnd=int(row["round"]),
                        sec=int(sec[i]),
                        t=int(live[i, :5].sum()),
                        ct=int(live[i, 5:].sum()),
                        question=f"Will {labels[j]} die within five seconds?",
                        pick=int(j),
                        risk=p[i].tolist(),
                        matched=q[i].tolist(),
                        live=live[i].tolist(),
                    )
                )
                events = [
                    f"{labels[b]} down +{t['dead'][i, b] / 64:.2f}s"
                    for b in np.argsort(t["dead"][i])
                    if t["dead"][i, b] <= 320
                ]
                answers.append(
                    dict(ok=bool(t["dead"][i, j] <= 320), won=bool(row.win), desc=" · ".join(events) or "No deaths")
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pulsecall.csv", index=False)
    print(df.query("(mode==0 and cut==.5) or (mode==1 and cut==.3)").round(5).to_string(index=False))
    for ok in [True, False]:
        j = next(i for i, c in enumerate(cards) if c["mode"] == 1 and answers[i]["ok"] == ok)
        print(cards[j]["match"], cards[j]["map"], cards[j]["rnd"], cards[j]["sec"], cards[j]["question"], answers[j])
    temp = Path(__file__).with_name("prismcall16.html").read_text()
    temp = temp.replace("Who meets whom?", "Five-second survival")

    def swap(s, a, b, insert):
        return s[: s.index(a)] + insert + s[s.index(b, s.index(a)) :]

    temp = swap(
        temp,
        '<option value="0">',
        "</select>",
        '<option value="0">All pauses</option><option value="1">No open line</option>',
    )
    temp = swap(
        temp,
        "<p>Each cell",
        "<footer>",
        """<p>Choose a player to inspect the forecast. The colored bar shows total
    death risk. A match means both players have their first firearm damage exchange with each other
    within three seconds.</p>""",
    )
    temp = swap(
        temp,
        "<p>Arrows",
        "<p>Offline",
        """<p>First alert per round at 50% risk, or 30% with no open static line.
    The two lists can overlap. Round end closes the observation window.</p>""",
    )
    temp = swap(
        temp,
        " el('readout').textContent",
        "function reset",
        """ el('readout').textContent='Death risk · '+pct(c.risk[c.pick]);
 const name=i=>(i<5?'T':'CT')+(1+i%5);
 el('cards').innerHTML='<article>'+c.risk.map((v,i)=>
 '<button data-slot="'+i+'" style="width:49%;margin:.5%;text-align:left;' +
 'background:linear-gradient(to right,#235e53 '+pct(v)+',#1d3343 '+pct(v)+')" '+
 (c.live[i]?'':'disabled')+'>'+name(i)+' · '+(c.live[i]?pct(v):'Out')+'</button>')
 .join('')+'</article>';
 function choose(i){
 el('detail').textContent=name(i)+' · Death risk '+pct(c.risk[i])+' · With a match '+pct(c.matched[i])+
 ' · Without a match '+pct(Math.max(0,c.risk[i]-c.matched[i]));
 }
 for(const b of document.querySelectorAll('[data-slot]')) b.onclick=()=>choose(+b.dataset.slot);
 choose(c.pick);
}
""",
    )
    value = json.dumps([cards, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (OUT / "dueldesk_local" / "pulse.html").write_text(temp.replace("__DATA__", value))


if __name__ == "__main__":
    main()
