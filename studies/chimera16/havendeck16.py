"""Friendly-only C4 exposure drill. Development preplant clocks.

Show surviving allies' distance to the current holder, including the
preceding two seconds, in 3D. These are straight gaps with no test for
walls or floor changes. Use unseen-opponent-free predictions from
havenview. Show the actual hit, reply and outcome only upon reveal.
"""

import json

import numpy as np
import pandas as pd
from grovedeck16 import page as carrier
from havenview16 import source, targets
from history16 import OUT, development
from leanwarn16 import bounds

MODES = ["All calls", "Ally within 300", "Ally beyond 600", "Possible step"]


def page():
    shell = carrier()
    a = shell[: shell.index("<option")].replace("The C4 route", "The return shot")
    a += "".join(f'<option value="{i}">{k}</option>' for i, k in enumerate(MODES))
    a += shell[shell.index("</select>") : shell.index("<h2")]
    a += '<h2 id="question">Will you take a hit without a teammate hitting back?</h2>\n'
    a += (
        shell[shell.index('<p id="readout">') : shell.index('<p id="check">')]
        .replace("Friendly routes", "Distance to you")
        .replace(
            "Shorter bars are nearer to your current closest site. Numbers show route units.",
            "Each bar shows a teammate’s distance to you in game units.",
        )
    )
    a += """
<p id="check"></p><p>Scrub back. Did your spacing change before the crossing?
Check whether your teammate could cover the same angle from their position.</p></article></aside></section>
<footer><button id="reveal">Reveal result</button><div id="result" aria-live="polite"></div></footer>
<p id="outcome"></p>
<p>First call per round at 25% risk outside the plant zones. The target is a unique first gun hit on you
within three seconds with no teammate damaging the shooter in the next second.
A reply can arrive after you die. A short round can leave too little time to answer.</p>
<p>Offline review with friendly movement and public counts. The live roster and probabilities stay fixed at pause.
Distances ignore walls. Potential step cues do not confirm hearing. The lists can overlap.</p>
</main>
"""
    a += shell[shell.index("<script>") : shell.index("  const a=c.slots")]
    a += """
  const d=c.slots.map(v=>v.dist[f]);
  el('step').textContent=d.length?'Closest teammate · '+Math.min(...d)+' units':'No living teammate at pause';
}
"""
    a += shell[shell.index("function render()") : shell.index(" el('estimate').textContent")]
    a += """
 el('estimate').textContent=pct(c.p)+' unreturned hit';
 el('base').textContent='First hit on you · '+pct(c.hit);
 el('ally').textContent='Teammate reply given a hit · '+pct(c.reply);
 el('check').textContent=c.cue?'Possible step during the prior half second.':'No qualifying step estimate.';
"""
    return a + shell[shell.index(" el('outcome').textContent") :]


def main():
    d, h = development()[:2]
    with np.load(OUT / "havenview-local.npz") as f:
        t = dict(f)
    r, c, live = source(d, h)
    np.testing.assert_array_equal(r, t["r"])
    np.testing.assert_array_equal(c, t["c"])
    t["ally"] = live & (np.arange(5) != c[:, None])
    y, q = targets(d, t)
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    pos = h[r, -5:, :5, :3]
    gap = np.linalg.norm(pos - pos[np.arange(len(r)), :, c, None, :], axis=-1)
    np.testing.assert_allclose(np.where(t["ally"], gap[:, -1], 9000).min(1), t["closest"], atol=0.01)
    p = t["factor"]
    np.testing.assert_allclose(p, t["hit"] * (1 - t["reply"]))
    cases = []
    answers = []
    rows = []
    for mode, gate in enumerate([r >= 0, t["closest"] <= 300, (t["count"] >= 2) & (t["closest"] > 600), t["step"]]):
        risk = gate & ~t["zone"]
        picks = np.flatnonzero(risk & (p >= 0.25))
        ids = picks[np.unique(seq[picks], return_index=True)[1]]
        ok = y["none"][ids]
        lo, hi = bounds(ok, d.series.to_numpy()[r[ids]])
        lag = q["lag"][ids][ok] / 64
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(seq[risk])),
                n=len(ids),
                hits=int(ok.sum()),
                false=int((~ok).sum()),
                answered=int(y["help"][ids].sum()),
                won=int(y["win"][ids].sum()),
                forecast=float(p[ids].mean()),
                rate=float(ok.mean()),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(lag)),
                second=int((lag >= 1).sum()),
            )
        )
        assert 0 < ok.sum() < len(ids)
        for i in ids[np.argsort(-p[ids], kind="stable")]:
            f = d.iloc[r[i]]
            slots = [
                dict(name=f"T{j + 1}", self=False, dist=np.rint(gap[i, :, j]).astype(int).tolist())
                for j in np.flatnonzero(t["ally"][i])
            ]
            cases.append(
                dict(
                    mode=mode,
                    slots=slots,
                    max=max([600] + [max(v["dist"]) for v in slots]),
                    match=" vs ".join(k.upper() for k in f.pair.split("|")),
                    meta=f"{f['map'].title()} · Round {f['round']} · {f.seconds:.0f}s after freeze",
                    play=f"You carry C4 as T{c[i] + 1}. {t['count'][i]} T vs {t['opp'][i]} CT.",
                    p=float(p[i]),
                    hit=float(t["hit"][i]),
                    reply=float(t["reply"][i]),
                    cue=bool(t["step"][i]),
                )
            )
            text = "No unique first hit in 3s"
            if y["struck"][i]:
                text = f"Hit +{q['lag'][i] / 64:.2f}s"
                if y["help"][i]:
                    j = q["reply"][i].argmin()
                    text += f" · T{j + 1} answered {q['reply'][i, j] / 64:.2f}s later"
                else:
                    text += " · No reply within 1s"
            if y["died"][i]:
                text += " · You died within 3s"
            if y["plant"][i]:
                text += f" · Plant +{q['delay'][i]:.2f}s"
            answers.append(dict(ok=bool(y["none"][i]), desc=text + (" · T won" if f.win else " · CT won")))
            if mode == 0 and r[i] in (22890, 25875, 25665):
                print(cases[-1], answers[-1])
    report = pd.DataFrame(rows)
    print(report.to_string(index=False))
    report.to_csv(OUT / "havendeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    out = OUT / "dueldesk_local"
    out.mkdir(exist_ok=True)
    (out / "haven.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
