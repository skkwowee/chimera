"""Review closing distance and heading toward a threatened teammate.

Only the observer and one ally appear. Show historical friendly motion
relative to the observer's facing at pause. No opponent information is
serialized. Training targets and anonymous cue estimates follow jettyview.
A qualifying event requires both players to stay out of specified firearm
events for the first 63 ticks after the warning. Development only.
"""

import json

import numpy as np
import pandas as pd
from history16 import OUT, development
from isledeck16 import MODES as OLD
from isledeck16 import page as shell
from jettyview16 import first
from leanwarn16 import bounds

MODES = ["All warnings", "Gap growing", "Closing in", "Ally ahead"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(a, b)
    s = s.replace("Who can answer?", "Cover the crossing").replace(
        "Will you take a hit without a teammate hitting back?", "Can you cover your teammate’s next move?"
    )
    s = s.replace("Distance to you", "Your last two seconds")
    s = s.replace(
        "Each bar shows a teammate’s distance to you in game units.",
        "Your heading at pause points up. Arrows show aim direction."
        '<svg id="diagram" viewBox="0 0 340 235" role="img" aria-label="Friendly positions and aim"></svg>'
        '<span style="color:#efba73">You</span> · <span style="color:#a0e7c5">Teammate</span>',
    )
    s = (
        s[: s.index("<p>First warning")]
        + """
<p>First warning at 7.5% risk per observer and round in each list. You are the closest living teammate at pause.
Watch for your ally’s first gun hit one to three seconds later, with no teammate damaging the shooter
in the next second. You must survive through the hit. If either of you fires or you take gun damage
before one second, the warning misses. Early round endings can shorten the response window.</p>
<p>Only friendly movement is shown. The plot omits walls and floors. Gap uses 3D distance.
The model assumes shared friendly telemetry, estimated sight and possible sound cues.
Demos cannot establish what was heard. Use the examples for review. Lists overlap.</p>
</main>
"""
        + s[s.index("<script>") :]
    )
    return (
        s[: s.index("  el('squad').replaceChildren()")]
        + """
  let svg='<path d="M170 10V225M10 117H330" stroke="#334955" stroke-dasharray="3 4"/>';
  for(let k=0;k<2;k++){
    const color=k?'#a0e7c5':'#efba73', trail=c.trails[k], [x,y,ang]=trail[f];
    const points=trail.slice(0,f+1).map(a=>a[0]+','+a[1]).join(' ');
    svg+='<polyline fill="none" stroke="'+color+'" points="'+points+'" stroke-width="3" opacity=".52"/>';
    svg+='<g transform="translate('+x+' '+y+') rotate('+ang+')" fill="'+color+'">';
    svg+='<circle r="6"/><path d="M-5 -9L0 -22L5 -9Z"/></g>';
  }
  el('diagram').innerHTML=svg;
  el('step').textContent=c.gap[f]+' units apart · '+c.diff[f]+'° between aim directions';
}
"""
        + s[s.index("function render()") : s.index(" el('estimate').textContent")]
        + """
 el('estimate').textContent=pct(c.p)+' qualifying risk';
 el('base').textContent=c.ally+' is the teammate to review.';
 el('ally').textContent='Watch the gap and both aim directions as you scrub.';
 el('check').textContent=c.note;
"""
        + s[s.index(" el('outcome').textContent") :]
    )


def trails(h, r, i, j):
    x = h[r, -5:][:, [i, j], :5].transpose(1, 0, 2)
    gap = np.linalg.norm(x[0, :, :3] - x[1, :, :3], axis=-1)
    diff = abs((x[0, :, 3] - x[1, :, 3] + 180) % 360 - 180)
    angle = np.deg2rad(x[0, -1, 3])
    a, b = np.cos(angle), np.sin(angle)
    xy = (x[:, :, :2] - x[0, -1, :2]) @ np.array([[b, -a], [-a, -b]])
    xy -= (xy.max((0, 1)) + xy.min((0, 1))) / 2
    scale = max((abs(xy) / [140, 87]).max(), 0.5)
    xy = xy / scale + [170, 117]
    yaw = x[0, -1, 3] - x[:, :, 3]
    return [np.rint(q).astype(int).tolist() for q in (np.concatenate([xy, yaw[:, :, None]], 2), gap, diff)]


def main():
    d, h = development()[:2]
    with np.load(OUT / "jettyview-local.npz") as f:
        t = dict(f)
    r, i, j = t["r"], t["i"], t["j"]
    assert ((i != j) & (i // 5 == j // 5)).all()
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] * 10 + i
    p = t["clear"]
    hit = t["valid"] & (t["lag"] >= 64)
    late = hit & (t["answer"] > 64)
    survived = (t["ifall"] == 0) | (t["ifall"] > t["lag"])
    ok = late & survived & (t["trigger"] >= 64) & (t["istruck"] >= 64)
    assert ok.sum() == 3187
    cases, answers, rows = [], [], []
    for mode, m in enumerate([r >= 0, t["change"] > 65, t["change"] < -65, t["ahead"]]):
        k = first(t, seq, p, m & (p >= 0.075))
        lead = t["lag"][k][ok[k]] / 64
        lo, hi = bounds(ok[k], d.series.to_numpy()[r[k]])
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(seq[m])),
                positive=len(np.unique(seq[m & ok])),
                n=len(k),
                hits=int(ok[k].sum()),
                false=int((~ok[k]).sum()),
                answered=int((hit[k] & ~late[k]).sum()),
                tooEarly=int((t["lag"][k] < 64).sum()),
                ending=int((ok[k] & ~t["full"][k]).sum()),
                forecast=float(p[k].mean()),
                rate=float(ok[k].mean()),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(lead)),
                two=int((lead >= 2).sum()),
            )
        )
        assert 0 < len(lead) < len(k)
        for a in k[np.argsort(-p[k], kind="stable")]:
            u = r[a]
            f = d.iloc[u]
            track, gap, diff = trails(h, u, i[a], j[a])
            assert abs(gap[-1] - t["gap"][a]) < 0.6
            side = "T" if i[a] < 5 else "CT"
            own = side + str(i[a] % 5 + 1)
            ally = side + str(j[a] % 5 + 1)
            change = round(t["change"][a])
            desc = (
                f"Gap grew by {change} units."
                if change > 0
                else f"Gap closed by {-change} units."
                if change < 0
                else "Gap held steady."
            )
            note = desc + f" You turned {t['turn'][a]:.0f}° in the last half second."
            cases.append(
                dict(
                    mode=mode,
                    match=" vs ".join(x.upper() for x in f.pair.split("|")),
                    meta=f"{f['map'].title()} · Round {f['round']} · {f.seconds:.0f}s after freeze",
                    play=f"You are {own}, closest to {ally}.",
                    p=float(p[a]),
                    ally=ally,
                    trails=track,
                    gap=gap,
                    diff=diff,
                    note=note,
                )
            )
            result = ["Target met" if ok[a] else "Miss"]
            if t["trigger"][a] < 64:
                result.append(f"One of you fired +{t['trigger'][a] / 64:.2f}s")
            if t["istruck"][a] < 64:
                result.append(f"You took damage +{t['istruck'][a] / 64:.2f}s")
            if t["valid"][a]:
                result.append(f"{ally} hit +{t['lag'][a] / 64:.2f}s")
                if t["answer"][a] <= 64:
                    who = "You" if t["mine"][a] == t["answer"][a] else "An ally"
                    result.append(f"{who} answered {t['answer'][a] / 64:.2f}s later")
                else:
                    result.append("No answer within 1s" if t["full"][a] else "No answer before round end")
                if not survived[a]:
                    result.append("You died by the hit")
            else:
                result.append("No unique hit on " + ally + " within 3s")
            result.append("T won" if f.win else "CT won")
            answers.append(dict(ok=bool(ok[a]), desc=" · ".join(result)))
            if mode == 0 and a in (134503, 44283, 46724):
                print(a, cases[-1]["match"], cases[-1]["meta"], own, ally, p[a], gap, answers[-1])
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "jettydeck.csv", index=False, float_format="%.9f")
    print(report.to_string(index=False))
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "jetty.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
