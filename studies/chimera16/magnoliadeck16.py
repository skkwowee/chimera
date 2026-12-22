"""Magnolia. Which teammate will fire and who gets the trade?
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
from magnoliascore16 import panels, read, targets
from salalbank16 import geometry
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Where is the next fight?", "Who shoots before the trade?")
    s = s.replace(" involved · ", " gun loss · ").replace("+' die'", "+' trade and live'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
Track both teams from this gun kill to two seconds later or the round ending.
The killer and the forecast player are ringed. Gold marks a second candidate for context.
All probabilities freeze at the pause. The clock starts immediately after the recorded kill.</p>
<p>Safe requires the ringed opponent to kill the killer and live to two seconds or round end.
Late requires that trade after one second. Hidden uses Safe with no estimated opponent line to the killer.
Quiet adds two filters to Late. No estimated line, and no potential trader fired or took HP loss in the last 250 ms.</p>
<p>Backup predicts the ringed player will shoot before or on the tick another teammate trades.
Second loss predicts the ringed player will die to the killer before another teammate trades.
Anyone else on that team can complete the trade, including the gold player.
Gunfire does not establish a target or an assist.</p>
<p>The roster shows the chance of falling to opposing gunfire and the chance of trading the original killer and living.
Compare Bound with Direct. Backup uses predicted firing with a trade less personal trade probability, floored at zero.
Lead is to the trade. T win uses Jasmine Finish.</p>
<p>Eye is estimated after smoke and flash checks.
Gun and Step are nearby demo events without another friendly source in range in the same bin.
Fired marks own gunfire. The final two history bins each cover 125 ms.
The review connects recorded poses at 125 ms intervals. Paths omit walls and height.
A cross marks the last live sample. Cues cannot establish what a player perceived or why they moved.</p>
"""
        + s[s.index("<script>") :]
    )


def main():
    z, y = load()
    d = development()[0]

    i, p = read(z, "strict", "bound")
    _, alt = read(z, "strict", "direct")
    ix = panels(z, i)
    who, short, events = targets(z)
    risk = p["cause"].sum(2)
    with np.load(OUT / "elderberryupdate-strict-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        change, keep = f["active"], f["keep"]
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
    valid = mask[b[:, None], slots]
    multiple = b[valid.sum(1) > 1]

    def table(pred):
        safe = pred["safe"][b, hero].reshape(n, 2, 5)
        hit = pred["cause"][b, hero].reshape(n, 2, 5).sum(1)
        events = pred["events"][b, hero]
        backup = (events[:, :, 3] - hit).clip(0)
        return [safe.sum(1), safe[:, 1], safe.sum(1), safe[:, 1], backup, events[:, :, 4]]

    credit, parallel = map(table, (p, alt))
    roster = np.zeros((n, 10))
    roster[b[:, None], slots] = credit[0]
    rules = [
        ("Safe · 60%", 0.60),
        ("Late · 19%", 0.19),
        ("Hidden · 48%", 0.48),
        ("Quiet · 18%", 0.18),
        ("Backup · 30%", 0.30),
        ("Second loss · 7%", 0.07),
    ]
    names = [role(k) for k in range(10)]
    cases, answers, rows = [], [], []
    for m, (name, cut) in enumerate(rules):
        eligible = ix["hidden"] if m == 2 else ix["quiet"] if m == 3 else multiple
        pick = credit[m].argmax(1)
        prob = credit[m][b, pick]
        ref = parallel[m][b, pick]
        src = hero
        dst = pick + 5 * (1 - hero // 5)
        aux = credit[4] if m < 4 else credit[0]
        candidate = (slots != dst[:, None]) & valid
        mate = slots[b, np.where(candidate, aux, -1).argmax(1)]
        lag = z["lost"][i, src]
        tag = who[i, src]
        traded = (tag < 10) & (tag % 5 == pick)
        ally = z["lost"][i, mate]
        finish = z["lost"][i, dst]
        safe = traded & (finish > 128)
        np.testing.assert_array_equal(safe, (short[i, src] < 10) & (short[i, src] % 5 == pick))
        other = (tag < 10) & ~traded
        shot = events[i, hero, pick, 3] > 0
        second = events[i, hero, pick, 4] > 0
        good = [safe, safe & (lag > 64), safe, safe & (lag > 64), other & shot, other & second][m]
        ids = eligible[prob[eligible] >= cut]
        assert (mate[ids] != dst[ids]).all() and mask[ids, mate[ids]].all()
        assert mask[ids, dst[ids]].all()
        assert mask[ids, src[ids]].all()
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
                traded=int(traded[take].sum()),
                both=int((safe[take] & (ally[take] > 128)).sum()),
                no_trade=int((tag[take] == 10).sum()),
                other_trade=int(other[take].sum()),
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
            close = list(dict.fromkeys([a, c, third]))
            layers = [slot for slot in range(10) if live[slot] and slot not in close] + close
            pose = x[u, :4].transpose(1, 0, 2)
            tags = np.zeros((10, 4, 4), int)
            tags[:, :, 0] = pose[:, :, 5]
            opp = np.arange(10)[:, None] // 5 != np.arange(10) // 5
            tags[:, :, 1] = (g[u, :, :, :, 3] * opp).any(2).T
            tags[:, 2:, 2:] = z["packets"][u, :, :, 4:][:, :, ::-1]
            actions = np.full((10, 4), "—", dtype="U5")
            actions[:, 2:] = np.where(z["packets"][u, :, :, 0], "Fired", "—")

            hit = f"{role(c)} trades {role(a)}"
            alone = f"{hit} and lives."
            late = f"{hit} after one second and lives."
            call = [
                alone,
                late,
                alone,
                late,
                f"{role(c)} fires by a teammate's trade of {role(a)}.",
                f"{role(a)} kills {role(c)} before being traded.",
            ][m]
            out = []
            for j0 in np.argsort(z["lost"][u], kind="stable"):
                tick = z["lost"][u, j0]
                if tick > 128 or not live[j0]:
                    continue
                source = who[u, j0]
                if source < 10:
                    attacker = (1 - j0 // 5) * 5 + source % 5
                    out.append(f"{role(attacker)} kills {role(j0)} at +{tick / 64:.3f} s")
                else:
                    out.append(f"{role(j0)} falls at +{tick / 64:.3f} s")
            if not out:
                out.append("No further casualties")
            for h in (c, third):
                if y["shot"][u, h] <= 128:
                    out.append(f"{role(h)} fires at +{y['shot'][u, h] / 64:.3f} s")
                else:
                    out.append(f"{role(h)} did not fire again")
            if keep[u]:
                out.append(f"T win estimate at +.50 s {change[u]:.1%}")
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

            note = f"Direct {ref[j]:.1%} · Watch {role(c)} and {role(third)}."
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
    table.to_csv(OUT / "magnoliadeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "magnolia.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
