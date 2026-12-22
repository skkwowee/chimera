"""Orchid. Who hits first after a teammate dies?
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
from orchidscore16 import masks, read, targets, unpack
from salalbank16 import geometry
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Where is the next fight?", "Who hits first?")
    s = s.replace(" involved · ", " exchange · ").replace("+' die'", "+' hit first'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
The ringed teammate had no firearm discharge or opposing gun damage exchange over the past half second.
Gold marks another living teammate if available. Forecasts use the full spectator view frozen at the kill.</p>
<p>Watch the first opposing gun damage exchange by three seconds or round end.
Same-tick ties between distinct exchanges count as unresolved.
Exposed means the player takes damage before firing.
Elsewhere means the exchange involves a different opponent from the killer.
Strike means the player deals the first damage to the killer. Duel counts either direction against the killer.</p>
<p>Safe requires Duel, then getting credit for killing the killer and surviving through the deadline.
Late safe requires the first exchange at least a second later.
Recover requires taking damage first in the duel and still getting a safe kill.</p>
<p>Lead is to that first exchange. Roster values predict a unique exchange and dealing damage first.
Compare Flow and Direct. T win uses Jasmine Finish. Tracks cover two seconds.
The event log covers three seconds and shows the marked players' first shots and exchanges plus all deaths.
A late success may require very little subsequent survival.</p>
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
    i, p, _ = read(z, "strict", "flow")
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

    def table(q):
        law, mark = unpack(z, i, q)
        return [
            law[:, :, :, :, 1].sum((2, 3, 4)),
            law.sum((2, 3, 4, 5)) - mark.sum((2, 3, 4)),
            mark[:, :, :, 0].sum((2, 3)),
            mark.sum((2, 3, 4)),
            mark[..., 0].sum((2, 3)),
            mark[:, :, 1, :, 0].sum(2),
            mark[:, :, :, 1:, 0].sum((2, 3)),
        ]

    credit, parallel = map(table, (p, alt))
    law = unpack(z, i, p)[0]
    risk = law.sum((2, 3, 4, 5))
    roster = law[:, :, :, :, 0].sum((2, 3, 4))
    rules = [
        ("Exposed · 30%", 0.30),
        ("Elsewhere · 84%", 0.84),
        ("Strike · 65%", 0.65),
        ("Duel · 88%", 0.88),
        ("Safe · 49%", 0.49),
        ("Late safe · 17%", 0.17),
        ("Recover · 7%", 0.07),
    ]
    names = [role(k) for k in range(10)]
    cases, answers, rows = [], [], []
    for m, (name, cut) in enumerate(rules):
        eligible = b[silent.any(1)]
        src = hero
        dst = np.where(silent, credit[m], -1).argmax(1)
        prob = credit[m][b, dst]
        ref = parallel[m][b, dst]
        candidate = (np.arange(10) // 5 == dst[:, None] // 5) & mask & (np.arange(10) != dst[:, None])
        mate = np.where(candidate.any(1), np.where(candidate, credit[3], -1).argmax(1), -1)
        lag = t["opening"][i, dst]
        yes = t["contact"][i, dst]
        challenge = yes & (t["opp"][i, dst] == hero)
        status = t["ending"][i, dst]
        kind = t["kind"][i, dst]
        safe = challenge & (status == 0)
        good = [
            yes & (kind == 1),
            yes & ~challenge,
            challenge & (kind == 0),
            challenge,
            safe,
            safe & (lag >= 64),
            safe & (kind != 0),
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
                unresolved=int((~yes[take]).sum()),
                early=int((yes[take] & (lag[take] < 64)).sum()),
                first_killer=int(challenge[take].sum()),
                safe=int((challenge[take] & (status[take] == 0)).sum()),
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

            title = f"{role(c)} faces {role(a)} in the first exchange"
            finish = f"{role(c)} kills {role(a)} and lives."
            call = [
                f"{role(c)} takes damage before firing.",
                f"{role(c)}'s first exchange is with someone other than {role(a)}.",
                title + " and deals the first damage.",
                title + ".",
                title + ". " + finish,
                title + ", at least a second later. " + finish,
                title + " and takes damage first. " + finish,
            ][m]
            log = []
            for h in close:
                shot = t["first"][u, h]
                if shot <= 192:
                    log.append((shot, 0, f"{role(h)} fires"))
                if t["contact"][u, h]:
                    foe = t["opp"][u, h]
                    src1, dst1 = (h, foe) if t["kind"][u, h] == 0 else (foe, h)
                    log.append((t["opening"][u, h], 1, f"{role(src1)} hits {role(dst1)}"))
            for h in np.flatnonzero(live):
                tick = t["dead"][u, h]
                if tick > 192:
                    continue
                opp = (1 - h // 5) * 5 + np.arange(5)
                attackers = opp[t["lethal"][u, 5 * opp + h % 5] == tick]
                action = f"{role(attackers[0])} kills {role(h)}" if len(attackers) == 1 else f"{role(h)} falls"
                log.append((tick, 2, action))
            out = [f"+{tick / 64:.3f} s {what}" for tick, _, what in sorted(set(log))]
            if not yes[j]:
                out.append(f"No unique first exchange for {role(c)}")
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
    table.to_csv(OUT / "orchiddeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "orchid.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
