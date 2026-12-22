"""Ulmus. Review the highest scoring pair after damage. Spectator only.

The forecast clock is +16. All calls close at +128. Any named
opposing gun kill in that interval counts for the pair, except the
delayed damage list which checks first damage in a given direction.
One qualifying clock per round and list. Lists can overlap.
"""

import json

import numpy as np
import pandas as pd
from balsadeck16 import screen
from cedarview16 import first
from history16 import OUT, development
from irokodeck16 import page as shell
from rotateroute16 import bootstrap
from salalbank16 import FILE
from scipy.spatial.distance import cdist
from tarndeck16 import role
from ulmusscore16 import BANK, REV, K, V, laws, read


def page():
    s = shell().replace("Can a teammate trade?", "Which shot could tip the round?")
    s = s.replace(
        "Watch the most likely duel. Who else could take the next shot before the three seconds run out?",
        "Pause a quarter second after the hit. Follow the two rings and compare the threats on both sides.",
    )
    s = s.replace("FORECAST · WITHIN 3 S", "FORECAST AT PAUSE").replace("Reveal the next 3 s", "Reveal the outcome")
    s = s.replace("−1 s", "−0.5 s").replace("'−0.5 s','−0.25 s','−0.125 s'", "'−0.375 s','Impact','−0.125 s'")
    s = s.replace("pct(c.fire[j])+\n       ' shot<br><small>'", "c.action[j][f]+'<br><small>'")
    assert "pct(c.fire" not in s
    s = s.replace("(f===0?['Eye']:['Eye','Gun','Step'])", "['Eye','Gun','Step']")
    s = s.replace("Rings mark the forecast pair", "Rings mark the forecast pair")
    s = s.replace("(cue||'—')", "(cue||'—')+' · '+pct(c.fire[j])+' fire first · '+pct(c.die[j])+' fall'")
    s = s.replace(
        "g.half+' hits had over half a second of warning.'", "g.one+' hits gave at least a second of warning.'"
    )
    return (
        s[: s.index("<p>For spectator replay")]
        + """
<p>For spectator review only. Both sides are shown, including unseen players.
This diagram omits walls and height. The rings mark a possible shooter and target.
Only players still alive at the pause have paths. Eye indicates possible sight after
estimated smoke and flash checks. Gun and Step are nearby cues without an in-range
friendly source in that bin. Fired marks the player’s own gunfire. Each bin spans
125 ms through the frame. These events cannot establish what a player noticed.</p>
<p>Each list keeps the first qualifying pause per round. Kill calls name both players
in the next 1.75 seconds. Cover requires a teammate of the wounded player to kill
the original shooter. The victim may still be alive. Other excludes both original players.
Gun and Step require a recent signal for the predicted shooter and no current estimated
sight of the chosen target. The sound may come from a different opponent. Late predicts
that pair’s first gun damage in the named direction after half a second from the pause.
Earlier damage in that direction is a miss.</p>
<p>Fire first means a shot within half a second before being hit, ties included.
Fall covers 1.75 seconds. The line indicator counts how many points out of nine
on the target are open from the shooter now and after 0.25, 0.50 and 0.75 seconds
of continued movement. The expected balance counts opposing deaths minus friendly
deaths from the pause for the wounded side. The win estimate uses Tupelo Context.
Compare finds a different series with similar remaining players, health, gear and range.</p>
"""
        + s[s.index("<script>") :]
    )


def main():
    d = development()[0]
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(BANK) as f:
        bank = dict(f)
    q = laws(t, read(t, "strict", "graph"))
    still = laws(t, read(t, "strict", "still"))
    n = len(t["r"])
    b = np.arange(n)
    live = t["alive"][:, :, 2]
    valid = live[:, V] & live[:, K]
    duel = (t["threat"][:, None] == V) & (K < 5) & (t["hero"][:, None] != K)
    other = ~t["roles"][:, :, :2].any(-1)
    seen = t["geom"][:, 5, K, V, 3] > 0
    cue = t["signal"][:, K, 3:6, 4:].any(2)
    modes = [
        ("Kill · 45%", 0.45, valid),
        ("Cover · 25%", 0.25, valid & duel),
        ("Step · 20%", 0.20, valid & ~seen & cue[..., 0]),
        ("Gun · 25%", 0.25, valid & ~seen & cue[..., 1]),
        ("Other · 20%", 0.20, valid & other[:, V] & other[:, K]),
        ("Late · 25%", 0.25, valid),
    ]
    cases, answers, rows = [], [], []
    names = [role(k) for k in range(10)]
    for m, (name, cut, mask) in enumerate(modes):
        scores = q["source"] if m != 5 else q["damage"] - q["early"]
        ref = still["source"] if m != 5 else still["damage"] - still["early"]
        pick = (scores * mask).argmax(1)
        p = scores[b, pick] * mask[b, pick]
        source = K[pick]
        target = V[pick]
        lag = t["dt"][b, target] - 16
        good = bank["killer"][b, target] == source % 5
        if m == 5:
            lag = bank["duel"][b, REV[pick]] - 16
            good = (lag > 32) & (lag <= 112)
        ids = b[p >= cut]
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
                eligible=len(np.unique(t["r"][mask.any(1)])),
                hits=len(lead),
                false=len(take) - len(lead),
                mean=float(p[take].mean()),
                rate=float(good[take].mean()),
                low=float(stats["low"]),
                high=float(stats["high"]),
                median=float(np.median(lead) / 64),
                half=int((lead > 32).sum()),
                one=int((lead >= 64).sum()),
                round_won=int(t["won"][hit].sum()),
                trades=int((t["outcome"][hit] == 3).sum()),
            )
        )
        src = t["pos"][take, source[take], 5]
        dst = t["pos"][take, target[take], 5]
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
            a, v, j = int(t["order"][u, source[u]]), int(t["order"][u, target[u]]), int(t["j"][u])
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
            call = f"{role(a)} kills {role(v)} by gun in the next 1.75 s."
            if m == 5:
                call = f"{role(a)} first hits {role(v)} by gun in 0.52 to 1.75 s."
            out = []
            lag0 = bank["duel"][u, REV[pick[u]]]
            if lag0 <= 128:
                out.append(f"{role(a)} hits {role(v)} at +{(lag0 - 16) / 64:.2f}s")
            else:
                out.append("No gun damage in the called direction")
            for k in np.argsort(t["dt"][u]):
                tick = t["dt"][u, k]
                if not 16 < tick <= 128:
                    continue
                line = f"{role(order[k])} falls at +{(tick - 16) / 64:.2f}s"
                shooter = bank["killer"][u, k]
                if shooter < 5:
                    line += f" to {role(order[(1 - k // 5) * 5 + shooter])}"
                out.append(line)
            if t["outcome"][u] == 3:
                out.append("Original shooter traded by the deadline")
            out.append("T won the round" if entry.win else "CT won the round")
            answers.append(dict(ok=bool(good[u]), text=" · ".join(out)))
            side = "T" if j < 5 else "CT"
            net = q["independent"][u] @ np.arange(-5, 6)
            value = f"{side} expected balance {net:+.2f} · {side} win {q['base'][u]:.1%}."
            seconds = t["context"][u, 1] * 90 + 0.25
            counts = " → ".join(map(str, np.rint(9 * bank["ray"][u, REV[pick[u]], :, 0]).astype(int)))
            note = f"{role(a)} to {role(v)} · Open points {counts}. Fixed positions {ref[u, pick[u]]:.1%}."
            orig = role(t["i"][u])
            cases.append(
                dict(
                    mode=m,
                    near=int(other),
                    match=" vs ".join(entry.pair.upper().split("|")),
                    meta=f"{entry['map'].title()} · Round {entry['round']} · {seconds:.2f}s after freeze",
                    p=float(p[u]),
                    hit=f"{orig} hit {role(j)} · {int(pose[j, -1, 5])} HP left",
                    call=call,
                    t=role(min(a, v)),
                    ct=role(max(a, v)),
                    names=names,
                    src=a,
                    dst=v,
                    action=actions.tolist(),
                    fire=q["onset"][u, order, 0].tolist(),
                    die=q["death"][u, order].tolist(),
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
    table.to_csv(OUT / "ulmusdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "ulmus.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
