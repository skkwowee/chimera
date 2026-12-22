"""Willowfin. Follow a player outside the original fight, spectator only.

Late calls always concern that player's first personal opposing gun kill
or death after impact. Trade includes early actions. Damage calls concern
their first opposing firearm HP exchange. First eligible alert per round
and list. All odds frozen at impact. Results stay hidden until reveal.
"""

import json

import numpy as np
import pandas as pd
from balsadeck16 import screen
from cedarview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap
from scipy.spatial.distance import cdist
from tarndeck16 import role
from viburnumdeck16 import page as shell
from willowfinnet16 import START, K, V
from willowfinscore16 import BANK, FILE, late, outside, read


def page():
    s = shell().replace("Who could fall together?", "Who joins the next fight?")
    s = s.replace(
        "Pause a quarter second after the hit. Follow the two rings and watch for a return kill.",
        "Pause at the hit and follow a different player. Will their next opponent be the original shooter?",
    )
    s = s.replace('max="4" value="4"', 'max="3" value="3"').replace("el('frame').value=4", "el('frame').value=3")
    s = s.replace("'−0.375 s','Impact','−0.125 s','Pause'", "'−0.25 s','−0.125 s','Impact'")
    assert "−0.375 s" not in s
    s = s.replace("Rings mark the forecast pair", "Rings mark the player and a possible opponent")
    return (
        s[: s.index("<p>For spectator review")]
        + """
<p>Offline spectator replay. Opposing tracks may be unseen. Only players alive at the hit
have paths. The drawing omits walls and height. Compare finds a different series with
similar range, numbers alive, health and gear. All odds are fixed at impact.</p>
<p>Each player to watch starts outside the original duel. Entry, Named, Step and Gun
require their first personal opposing gun kill or death to occur 1 to 3 seconds later.
For Entry, Step and Gun the opponent is a camera hint. Named requires both players and
the direction shown. Outside hit calls the first opposing bullet damage in either
direction for a teammate of the wounded player. That player must take the hit from
the named third party 1 to 3 seconds later. Ties between opponents miss.</p>
<p>Trade requires a kill first and death by a surviving ally of the victim within two
seconds, all within three seconds of impact. Lead is to the return kill.
Open points counts clear samples out of nine from the watched player to the other ring
at impact and after .25, .50 and .75 seconds of continued motion.</p>
<p>Eye indicates possible sight after smoke and flash estimates. Gun and Step mark nearby
cues without a nearby friendly source in that bin. Fired marks own gunfire. The first frame
shows sight only. Later bins cover the last 125 ms. Step and Gun lists require a cue in the
last quarter second with no estimated enemy sight now. Perception is unknown.
Fire first covers the next half second, before taking gun damage or tied. Fall covers two seconds.
Win averages current conditions and projected losses over two seconds.</p>
"""
        + s[s.index("<script>") :]
    )


def main():
    d = development()[0]
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(BANK) as f:
        bank = dict(f)
    with np.load(START) as f:
        ray = f["ray"]
    q = read(t, "strict", "branch")
    line = read(t, "strict", "line")
    with np.load(OUT / "willowfinvalue-strict-local.npz") as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        win = f["half"]
    n = len(t["r"])
    b = np.arange(n)
    away = outside(t)
    seen = t["geom"][:, 3, V, K, 3].reshape(n, 10, 5).any(2)
    cue = t["signal"][:, :, 2:4, 4:].any(2)
    modes = [
        ("Entry · 45%", 0.45),
        ("Named · 20%", 0.20),
        ("Outside hit · 12%", 0.12),
        ("Trade · 10%", 0.10),
        ("Step · 35%", 0.35),
        ("Gun · 40%", 0.40),
    ]
    cases, answers, rows = [], [], []
    names = [role(k) for k in range(10)]
    for m, (name, cut) in enumerate(modes):
        mask = away.copy()
        x = late(q["gun"])[..., :10]
        z = late(line["gun"])[..., :10]
        scores = x.sum(2)
        ref = z.sum(2)
        other = x.argmax(2)
        if m >= 4:
            mask &= ~seen & cue[..., m - 4]
        if m == 1:
            scores = x.max(2)
            ref = np.take_along_axis(z, other[..., None], 2).squeeze(-1)
        if m == 2:
            eligible = (V < 5) & (t["threat"][:, None] != K) & t["live"][:, K]
            eligible = eligible.reshape(n, 10, 5)
            x = late(q["hp"])[..., :5] * eligible
            mask &= eligible.any(2)
            other = x.argmax(2)
            scores = x.max(2)
            ref = np.take_along_axis(late(line["hp"]), other[..., None], 2).squeeze(-1)
        if m == 3:
            scores = q["after"][:, :, 2]
            ref = line["after"][:, :, 2]
            other = (q["gun"][:, :, 5:10] + q["gun"][:, :, 15:20]).argmax(2) + 5
        source = (scores * mask).argmax(1)
        p = scores[b, source] * mask[b, source]
        which = other[b, source]
        pick = 5 * source + which % 5
        target = K[pick]
        lag = bank["lag"][b, source]
        tag = bank["role"][b, source]
        good = (lag >= 64) & (tag < 10)
        if m == 1:
            good &= tag == which
        if m == 2:
            lag = bank["touch"][b, source]
            good = (lag >= 64) & (bank["actor"][b, source] == which)
        if m == 3:
            lag = t["dt"][b, source]
            good = (tag >= 5) & (tag < 10) & (bank["fate"][b, source] == 2)
        ids = b[p >= cut]
        take = ids[first(t["r"][ids], t["clock"][ids], p[ids])]
        take = take[np.argsort(-p[take], kind="stable")]
        r = t["r"][take]
        hit = take[good[take]]
        lead = lag[hit]
        assert ((lead > 0) & (lead <= 192)).all() and len(lead)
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
        src = t["pos"][take, source[take], 3]
        dst = t["pos"][take, target[take], 3]
        design = np.c_[
            src[:, 5] / 50,
            dst[:, 5] / 50,
            np.linalg.norm(src[:, :3] - dst[:, :3], axis=1) / 700,
            t["alive"][take, :, 0].reshape(-1, 2, 5).sum(2),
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
            live = t["alive"][u, order, 0]
            assert live[a] and live[v]
            layers = [k for k in range(10) if live[k] and k not in (a, v)] + [a, v]
            pose = t["pos"][u, order, :4]
            tags = np.zeros((10, 4, 4), int)
            tags[:, :, 0] = pose[:, :, 5]
            eye = t["geom"][u, :4, :, :, 3]
            mask = np.arange(10)[:, None] // 5 != np.arange(10) // 5
            tags[:, :, 1] = (eye * mask).any(2).T[order]
            tags[:, 1:, 2:] = t["signal"][u, order, 1:4, 4:][:, :, ::-1]
            actions = np.where(t["signal"][u, order, :4, 0], "Fired", "—")
            actions[:, 0] = "—"
            call = f"Watch {role(a)} for their first gun kill or death in 1–3 s. Possible opponent {role(v)}."
            if m == 1:
                winner, loser = (a, v) if which[u] >= 5 else (v, a)
                call = f"First lethal exchange for {role(a)} in 1–3 s. {role(winner)} kills {role(loser)}."
            if m == 2:
                call = f"First damage for {role(a)} in 1–3 s. {role(v)} hits {role(a)}."
            if m == 3:
                call = f"{role(a)} gets a gun kill and is traded within 3 s. Possible opponent {role(v)}."
            out = []
            if m == 2:
                dt = bank["touch"][u, source[u]]
                tag0 = bank["actor"][u, source[u]]
                if dt > 192:
                    out.append("No opposing gun damage for this player")
                elif tag0 == 10:
                    out.append(f"Damage tie at +{dt / 64:.2f}s")
                else:
                    foe = order[(1 - source[u] // 5) * 5 + tag0 % 5]
                    shooter, victim = (a, foe) if tag0 >= 5 else (foe, a)
                    out.append(f"{role(shooter)} hits {role(victim)} at +{dt / 64:.2f}s")
            for k in np.argsort(t["dt"][u]):
                tick = t["dt"][u, k]
                if not 0 < tick <= 192:
                    continue
                msg = f"{role(order[k])} falls at +{tick / 64:.2f}s"
                by = bank["gun"][u, 5 * k : 5 * k + 5]
                if by.min() == tick:
                    msg += f" to {role(order[(1 - k // 5) * 5 + by.argmin()])}"
                out.append(msg)
            if not out:
                out.append("No deaths in three seconds")
            out.append("T won the round" if entry.win else "CT won the round")
            answers.append(dict(ok=bool(good[u]), text=" · ".join(out)))
            side = "T" if j < 5 else "CT"
            net = q["death"][u, 5:].sum() - q["death"][u, :5].sum()
            value = f"{side} expected 2 s balance {net:+.2f} · {side} win {win[u]:.1%}."
            seconds = t["context"][u, 1] * 90
            counts = " → ".join(map(str, np.rint(9 * ray[u, pick[u], :, 0]).astype(int)))
            note = f"{role(a)} to {role(v)} · Open points {counts}. Without routes {ref[u, source[u]]:.1%}."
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
                    fire=q["turn"][u, order, 0].tolist(),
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
    table.to_csv(OUT / "willowfindeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "willowfin.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
