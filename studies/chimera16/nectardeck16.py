"""Nectar. After a silent half second, which teammate fires?
One first call per round per list. Only the reveal uses actual
subsequent kills, survival and T win. Both teams visible.
"""

import json

import numpy as np
import pandas as pd
from balsadeck16 import screen
from cedarview16 import first
from dahliadeck16 import page as shell
from dahliagrid16 import OFF, grid
from heatherscore16 import OUT, bootstrap, development, load
from nectarrank16 import integrate
from nectarscore16 import masks, read, targets, unpack
from salalbank16 import geometry
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Where is the next fight?", "Who breaks the silence?")
    s = s.replace(" involved · ", " fires · ").replace("+' die'", "+' first HP'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
The ringed teammate had no firearm discharge or opposing gun damage exchange over the past half second.
Gold marks another living teammate if available. Forecasts use the full spectator view frozen at the kill.</p>
<p>Fire requires a shot by three seconds or round end. Late requires the first shot to come at least a second later.
Late hit also requires gun damage to a unique first opponent. Challenge requires that opponent to be the killer.
Late safe requires a late first shot, a challenge, killing that opponent and surviving to the deadline.
Tag requires a challenge and a teammate finishing that opponent. A shot need not be aimed at the killer.</p>
<p>Race requires two or more quiet candidates. The named player must be the first of those to fire,
at least one second after the pause. A tied first shot misses here. The log shows those candidates' first shots.
First target always refers to the opponent the player damages first, regardless of who takes damage first.</p>
<p>Lead is to first discharge. Roster values predict firing and damaging a unique first opponent.
Compare Chain and Direct. T win uses Jasmine Finish. Tracks cover two seconds.
The event log covers all three. A late success may require very little subsequent survival.</p>
<p>Eye is estimated after smoke and flash checks.
Gun and Step are nearby demo events without another friendly source in range in the same bin.
Fired marks own gunfire. The final two history bins each cover 125 ms.
The review connects recorded poses at 125 ms intervals. Paths omit walls and height.
A cross marks the last live sample. Cues cannot establish what a player perceived or why they moved.</p>
"""
        + s[s.index("<script>") :]
    )


def main():
    z, _ = load()
    d = development()[0]
    t = targets(z)
    i, p, _ = read(z, "strict", "chain")
    _, alt, _ = read(z, "strict", "direct")
    silent = masks(z, t, i)["quiet"]
    x = grid(z)
    g = geometry(z["frame"], x[:, :4], np.arange(len(x)), z["seconds"][:, None] + OFF[:4] / 64)
    with np.load(OUT / "jasminevalue-strict-local.npz") as f:
        np.testing.assert_array_equal(f["idx"], i)
        win = np.full(len(z["i"]), np.nan)
        win[i] = f["finish"]
        assert np.isfinite(win[i]).all()
    n = len(i)
    hero = z["i"][i]
    r = z["r"][i]
    b = np.arange(n)
    mask = z["live"][i]

    slots = (1 - hero // 5)[:, None] * 5 + np.arange(5)

    def table(q):
        clock, law, mark = unpack(z, i, q)
        race = np.zeros_like(r, dtype=float)[:, None].repeat(10, axis=1)
        timing = clock[b[:, None], slots].astype(float) * silent[b[:, None], slots, None]
        race[b[:, None], slots] = integrate(timing)[:, :, 3:].sum(2)
        return [
            clock.sum(2),
            clock[:, :, 3:].sum(2),
            law[:, :, 3:].sum((2, 3, 4)),
            mark.sum((2, 3)),
            mark[:, :, 3:, 4].sum(2),
            mark[..., 2:4].sum((2, 3)),
            race,
        ]

    credit, parallel = map(table, (p, alt))
    risk = credit[0]
    roster = unpack(z, i, p)[1].sum((2, 3, 4))
    rules = [
        ("Fire · 92%", 0.92),
        ("Late · 43%", 0.43),
        ("Late hit · 31%", 0.31),
        ("Challenge · 66%", 0.66),
        ("Late safe · 16%", 0.16),
        ("Tag · 5.5%", 0.055),
        ("Race · 25%", 0.25),
    ]
    names = [role(k) for k in range(10)]
    cases, answers, rows = [], [], []
    for m, (name, cut) in enumerate(rules):
        eligible = b[silent.sum(1) > int(m == 6)]
        src = hero
        dst = np.where(silent, credit[m], -1).argmax(1)
        prob = credit[m][b, dst]
        ref = parallel[m][b, dst]
        candidate = (np.arange(10) // 5 == dst[:, None] // 5) & mask & (np.arange(10) != dst[:, None])
        mate = np.where(candidate.any(1), np.where(candidate, credit[3], -1).argmax(1), -1)
        lag = t["first"][i, dst]
        yes = lag <= 192
        late = yes & (lag >= 64)
        hit = t["unique"][i, dst]
        challenge = hit & (t["foe"][i, dst] == hero)
        status = t["status"][i, dst]
        ahead = (np.where(silent & (np.arange(10) != dst[:, None]), t["first"][i], 193) > lag[:, None]).all(1)
        good = [
            yes,
            late,
            late & hit,
            challenge,
            late & challenge & (status == 4),
            challenge & (status // 2 == 1),
            late & ahead,
        ][m]
        ids = eligible[prob[eligible] >= cut]
        assert silent[ids, dst[ids]].all()
        take = ids[first(r[ids], z["tick"][i[ids]], prob[ids])]
        take = take[np.argsort(-prob[take], kind="stable")]
        s = take[good[take]]
        lead = lag[s]
        assert 0 < len(s) < len(take)
        stat = bootstrap(d, r[take])(good[take].astype(float))
        rows.append(
            dict(
                mode=name,
                n=len(take),
                eligible=len(np.unique(r[eligible])),
                hits=len(s),
                false=len(take) - len(s),
                mean=float(prob[take].mean()),
                rate=good[take].mean(),
                low=float(stat["low"]),
                high=float(stat["high"]),
                median=float(np.median(lead) / 64),
                one=int((lead >= 64).sum()),
                direct=float(ref[take].mean()),
                silent=int((~yes[take]).sum()),
                early=int((lag[take] < 64).sum()),
                first_killer=int(challenge[take].sum()),
                safe=int((challenge[take] & (status[take] == 4)).sum()),
                side_win=int((d.win.to_numpy()[r[s]] == (dst[s] < 5)).sum()),
            )
        )
        a0 = x[i[take], 3, src[take]]
        b0 = x[i[take], 3, dst[take]]
        design = np.c_[
            a0[:, 5] / 50,
            b0[:, 5] / 50,
            np.linalg.norm(a0[:, :3] - b0[:, :3], axis=1) / 700,
            z["live"][i[take]].reshape(-1, 2, 5).sum(2),
            z["plant"][i[take]],
            a0[:, 7] / 4000,
            b0[:, 7] / 4000,
        ]
        cost = cdist(design, design)
        series = d.series.to_numpy()[r[take]]
        cost[series[:, None] == series] = np.inf
        neighbor = cost.argmin(1)
        assert (series != series[neighbor]).all()
        near = neighbor + len(cases)
        printed = set()
        for j, other in zip(take, near, strict=True):
            u = i[j]
            entry = d.iloc[r[j]]
            a, c, k = map(int, (src[j], dst[j], hero[j]))
            third = int(mate[j])
            live = z["live"][u]
            assert live[a] and live[c] and live[k]
            close = [a, c] + ([third] if third >= 0 else [])
            layers = [slot for slot in range(10) if live[slot] and slot not in close] + close
            pose = x[u, :4].transpose(1, 0, 2)
            tags = np.zeros((10, 4, 4), int)
            tags[:, :, 0] = pose[:, :, 5]
            opp = np.arange(10)[:, None] // 5 != np.arange(10) // 5
            tags[:, :, 1] = (g[u, :, :, :, 3] * opp).any(2).T
            tags[:, 2:, 2:] = z["packets"][u, :, :, 4:][:, :, ::-1]
            actions = np.full((10, 4), "—", dtype="U5")
            actions[:, 2:] = np.where(z["packets"][u, :, :, 0], "Fired", "—")

            title = f"{role(c)}'s first damage is to {role(a)}"
            call = [
                f"{role(c)} fires.",
                f"{role(c)} first fires at least a second later.",
                f"{role(c)} opens late and deals damage.",
                title + ".",
                f"{role(c)} opens late. {title}, then kills them and lives.",
                title + " and a teammate finishes the kill.",
                f"{role(c)} is first among the quiet players to fire, at least a second later.",
            ][m]
            log = []
            for h in sorted(set(close) | set(np.flatnonzero(silent[j]))) if m == 6 else close:
                shot = t["first"][u, h]
                if shot <= 192:
                    log.append((shot, 0, f"{role(h)} fires"))
                if t["unique"][u, h]:
                    log.append((t["dt"][u, h], 1, f"{role(h)} hits {role(t['foe'][u, h])}"))
            for h in np.flatnonzero(live):
                tick = t["dead"][u, h]
                if tick > 192:
                    continue
                opp = (1 - h // 5) * 5 + np.arange(5)
                attackers = opp[t["lethal"][u, 5 * opp + h % 5] == tick]
                action = f"{role(attackers[0])} kills {role(h)}" if len(attackers) == 1 else f"{role(h)} falls"
                log.append((tick, 2, action))
            out = [f"+{tick / 64:.3f} s {what}" for tick, _, what in sorted(log)]
            if lag[j] > 192:
                out.append(f"{role(c)} stayed silent")
            out.append("T won the round" if entry.win else "CT won the round")
            observed = x[u, 3:].transpose(1, 0, 2).copy()
            end = np.where(observed[:, :, 5] > 0, np.arange(17), -1).max(1)
            assert np.array_equal(end >= 0, live)
            for f in range(1, 17):
                lost = observed[:, f, 5] <= 0
                observed[lost, f] = observed[lost, f - 1]
            answers.append(
                dict(
                    ok=bool(good[j]),
                    text=" · ".join(out),
                    end=end.tolist(),
                    wide=screen(observed, np.flatnonzero(live)),
                    close=screen(observed, close),
                )
            )

            note = f"Direct {ref[j]:.1%} · Watch {role(c)} after the quiet spell."
            plant = "Planted" if z["plant"][u] else "Before plant"
            value = f"{plant} · T win {win[u]:.1%}."
            cases.append(
                dict(
                    mode=m,
                    near=int(other),
                    match=" vs ".join(entry.pair.upper().split("|")),
                    meta=f"{entry['map'].title()} · Round {entry['round']} · {z['seconds'][u]:.2f}s after freeze",
                    p=float(prob[j]),
                    hit=f"{role(k)} killed {role(z['j'][u])}",
                    call=call,
                    t=role(min(a, c)),
                    ct=role(max(a, c)),
                    names=names,
                    src=a,
                    dst=c,
                    ally=third,
                    action=actions.tolist(),
                    fire=risk[j].tolist(),
                    die=roster[j].tolist(),
                    order=layers,
                    wide=screen(pose, np.flatnonzero(live)),
                    close=screen(pose, close),
                    tags=tags.tolist(),
                    value=value,
                    live=live.tolist(),
                    note=note,
                )
            )
            if good[j] not in printed:
                printed.add(good[j])
                print(
                    m,
                    u,
                    cases[-1]["match"],
                    cases[-1]["meta"],
                    cases[-1]["hit"],
                    call,
                    prob[j],
                    note,
                    value,
                    answers[-1]["text"],
                )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "nectardeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "nectar.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
