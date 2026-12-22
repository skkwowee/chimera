"""Salal. Earliest qualifying pause per round and list. Spectator only.

Each replay stops 16 ticks after a fresh gun injury, with a response
still possible. Named hit requires the FIRST teammate gun damage on the
shooter to come in +33..128 after injury. The victim cannot count.
Trade list scores the trade alone without requiring a named helper.
Display roles in original side order. Outcomes enter only the reveal,
retrospective miss filter and summary. Lists and episodes can overlap.
"""

import json

import numpy as np
import pandas as pd
import salalplus16
from balsadeck16 import screen
from cedarview16 import first
from history16 import OUT, development
from irokodeck16 import page as shell
from rotateroute16 import bootstrap
from salalbank16 import FILE
from salalscore16 import open_cases, read
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Can a teammate trade?", "Who covers the hit?")
    s = s.replace(
        "Watch the most likely duel. Who else could take the next shot before the three seconds run out?",
        "Pause a quarter second after the hit. Watch who can get an angle on the shooter.",
    )
    s = s.replace("FORECAST · WITHIN 3 S", "FORECAST AT PAUSE").replace("Reveal the next 3 s", "Reveal the outcome")
    s = s.replace("−1 s", "−0.5 s").replace("'−0.5 s','−0.25 s','−0.125 s'", "'−0.375 s','Impact','−0.125 s'")
    s = s.replace("pct(c.fire[j])+\n       ' shot<br><small>'", "c.action[j][f]+'<br><small>'")
    assert "pct(c.fire" not in s
    s = s.replace("(f===0?['Eye']:['Eye','Gun','Step'])", "['Eye','Gun','Step']")
    s = s.replace("Rings mark the forecast pair", "Rings mark shooter and likely helper")
    return (
        s[: s.index("<p>For spectator replay")]
        + """
<p>Both sides are shown for spectator review. The diagram omits walls and height. Rings mark
the original shooter and a possible helper. Only players alive at the pause have paths.
Eye means potential sight of any opponent after estimated smoke and flash checks. Gun and
Step mark nearby sound events without a friendly source in range in that bin. Fired
marks a player's own gunfire. Each bin spans 0.125 seconds through the selected frame.
The demo cannot tell us what a player noticed.</p>
<p>Pick a list. Each takes the first call per round. A named hit requires the first gun
damage by a teammate of the injured player against the shooter to land 33 to 128 ticks
after impact, or 17 to 112 ticks from the pause. The injured player's own response does
not count. An earlier helper hit spoils that call. Trade instead requires the shooter
to kill the injured player by gun and then die to any teammate by gun by the same deadline.
That teammate has to survive the kill tick. Lead is measured from the pause to the named
hit or trade. Compare finds another series with similar equipment, range, health and numbers.</p>
<p>New line means the helper has estimated sight of the shooter now but lacked it at impact.
Sound lists require no estimated sight of the shooter at the pause. A nearby cue could
come from a different opponent. Paths projects each helper and shooter by up to three quarters of a second.
The stale probability keeps the geometry from impact while updating the events and roster.
Each list is exploratory. Review is offline only.</p>
"""
        + s[s.index("<script>") :]
    )


def main():
    d = development()[0]
    with np.load(FILE) as f:
        t = dict(f)
    q = read(t, "strict", "full")
    stale = read(t, "strict", "stale")
    projected = read(t, "strict", "motion", salalplus16)
    clear = open_cases(t)
    b = np.arange(len(q))
    helper = q[:, :5].argmax(1)
    seen = t["geom"][b, 5, helper, t["threat"], 3] > 0
    before = t["geom"][b, 3, helper, t["threat"], 3] > 0
    cue = t["signal"][b, helper, 3:6, 4:].any(1)
    modes = [
        ("Helper · 30%", 0.30, clear),
        ("New line · 20%", 0.20, clear & seen & ~before),
        ("Step · 15%", 0.15, clear & ~seen & cue[:, 0]),
        ("Gun · 20%", 0.20, clear & ~seen & cue[:, 1]),
        ("Paths · 30%", 0.30, clear),
        ("Any trade · 35%", 0.35, clear),
    ]
    cases, answers, rows = [], [], []
    names = [role(k) for k in range(10)]
    for m, (name, cut, valid) in enumerate(modes):
        model = projected if m == 4 else q
        chosen = model[:, :5].argmax(1)
        p = model[b, chosen]
        good = (t["first"] > 32) & (t["name"] == chosen)
        lag = t["first"] - 16
        if m == 5:
            p = q[:, 15]
            lag = t["dead"] - 16
            good = t["outcome"] == 3
        ids = b[valid & (p >= cut)]
        take = ids[first(t["r"][ids], t["clock"][ids], p[ids])]
        take = take[np.argsort(-p[take], kind="stable")]
        r = t["r"][take]
        hit = take[good[take]]
        lead = lag[hit]
        assert ((lead > 0) & (lead <= 112)).all() and len(lead)
        stats = bootstrap(d, r)(good[take].astype(float))
        rows.append(
            dict(
                mode=name,
                n=len(take),
                eligible=len(np.unique(t["r"][valid])),
                hits=len(lead),
                false=len(take) - len(lead),
                mean=float(p[take].mean()),
                rate=float(good[take].mean()),
                low=float(stats["low"]),
                high=float(stats["high"]),
                median=float(np.median(lead) / 64),
                half=int((lead > 32).sum()),
                one=int((lead >= 64).sum()),
                early=int((t["first"][take] <= 32).sum()),
                round_won=int(t["won"][hit].sum()),
                trades=int((t["outcome"][hit] == 3).sum()),
            )
        )
        src = t["pos"][take, t["threat"][take], 5]
        dst = t["pos"][take, chosen[take], 5]
        design = np.c_[
            src[:, 5] / 50,
            dst[:, 5] / 50,
            np.linalg.norm(src[:, :3] - dst[:, :3], axis=1) / 700,
            t["alive"][take, :, 2].reshape(-1, 2, 5).sum(2),
            t["j"][take] // 5,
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
        for u, other in zip(take, near, strict=True):
            entry = d.iloc[t["r"][u]]
            a, v, j = int(t["i"][u]), int(t["order"][u, chosen[u]]), int(t["j"][u])
            order = t["order"][u]
            live = t["alive"][u, order, 2]
            assert live[a] and live[v]
            layers = [k for k in range(10) if live[k] and k not in (a, v)] + [a, v]
            pose = t["pos"][u, order, 1:6]
            tags = np.zeros((10, 5, 4), int)
            tags[:, :, 0] = pose[:, :, 5]
            eye = t["geom"][u, 1:, :, :, 3]
            mask = np.arange(10)[:, None] // 5 != np.arange(10) // 5
            tags[:, :, 1] = (eye * mask).any(2).T[order]
            tags[:, :, 2:] = t["signal"][u, order, 1:, 4:][:, :, ::-1]
            actions = np.where(t["signal"][u, order, 1:, 0], "Fired", "—")
            call = f"{role(v)} lands the first helper hit on {role(a)}, 0.27 to 1.75 s from now."
            if m == 5:
                call = f"A teammate trades {role(j)} by killing {role(a)} within 1.75 s."
            out = []
            if t["first"][u] <= 128:
                who = role(order[t["name"][u]])
                out.append(f"First helper hit by {who} at +{(t['first'][u] - 16) / 64:.2f}s")
            else:
                out.append("No qualifying helper hit")
            for h in np.argsort(t["dt"][u]):
                tick = t["dt"][u, h]
                if not 16 < tick <= 128:
                    continue
                line = f"{role(order[h])} falls at +{(tick - 16) / 64:.2f}s"
                if h == t["threat"][u] and t["source"][u] >= 0:
                    line += f" to {role(t['source'][u])}"
                if h == t["hero"][u] and t["lost"][u]:
                    line += f" to {role(a)}"
                out.append(line)
            out.append("Trade confirmed" if t["outcome"][u] == 3 else "No qualifying trade")
            out.append("T won the round" if entry.win else "CT won the round")
            answers.append(dict(ok=bool(good[u]), text=" · ".join(out)))
            side = "T" if j < 5 else "CT"
            value = f"Trade {model[u, 15]:.1%} · Shooter survives {model[u, 12]:.1%} · {side} win {model[u, 16]:.1%}."
            seconds = t["context"][u, 1] * 90 + 0.25
            note = f"{role(v)} first helper hit {model[u, chosen[u]]:.1%} · Stale {stale[u, chosen[u]]:.1%}."
            cases.append(
                dict(
                    mode=m,
                    near=int(other),
                    match=" vs ".join(entry.pair.upper().split("|")),
                    meta=f"{entry['map'].title()} · Round {entry['round']} · {seconds:.2f}s after freeze",
                    p=float(p[u]),
                    hit=f"{role(a)} hit {role(j)} · {int(pose[j, -1, 5])} HP left",
                    call=call,
                    t=role(min(a, v)),
                    ct=role(max(a, v)),
                    names=names,
                    src=a,
                    dst=v,
                    action=actions.tolist(),
                    order=layers,
                    wide=screen(pose, np.flatnonzero(live)),
                    close=screen(pose, [a, v]),
                    tags=tags.tolist(),
                    value=value,
                    live=live.tolist(),
                    note=note,
                )
            )
            if good[u] not in printed:
                printed.add(good[u])
                print(
                    m,
                    u,
                    cases[-1]["match"],
                    cases[-1]["meta"],
                    cases[-1]["hit"],
                    call,
                    p[u],
                    note,
                    value,
                    answers[-1]["text"],
                )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "salaldeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "salal.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
