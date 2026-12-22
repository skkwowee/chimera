"""Sapphire. Who answers the trade?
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
from salalbank16 import geometry
from sapphirescore16 import collapse, panels, read, targets, truth, unpack, values
from sapphirescore16 import names as shooters
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Where is the next fight?", "Who answers the trade?")
    s = s.replace(" involved · ", " falls · ").replace("+' die'", "+' scores'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
Freeze at a gun kill that puts one team a player ahead. Predict the first change in numbers within five seconds.
Count simultaneous deaths together and freeze the roster at round end.</p>
<p>Drop means that change erases the lead. Late requires a Drop at least one second away.
Quiet also requires a second before any new gunfire. The clock starts right after the current kill.
Back requires the original leader to get ahead again on the next change within two seconds of the Drop.
Answer also requires the equalizing gun shooter to fall on that recovery.
Through means the other side takes the lead instead, including an immediate jump of two or more.</p>
<p>Rings mark a possible equalizing gun kill. Gold marks the current shooter if distinct.
Only Pair and Late pair require both names. Late pair also requires a second before the kill.
Lead measures time to the Drop on correct calls. Falls and Scores show the next casualty and gun shooter
probabilities across both teams for the first change, using the lowest victim slot for ties
and naming a shooter only for a single opposing gun death.</p>
<p>Compare Relay with Direct. Jasmine Finish estimates T win. Tracks cover two seconds.
The seven-second log includes the first new shot, marked players’ first shots and all deaths.</p>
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
    i, p, _ = read(z, "strict", "relay")
    _, alt, _ = read(z, "strict", "direct")
    opening = panels(z, t, i)["ahead"]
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

    law = unpack(p)
    direct = unpack(alt)
    correct = truth(z, t, i)
    v = values(z, i, law)
    risk = law.sum((1, 3, 4))
    roster = shooters(law)
    rules = [
        ("Drop · 66%", 0.66),
        ("Late · 37%", 0.37),
        ("Quiet · 3.5%", 0.035),
        ("Back · 16%", 0.16),
        ("Answer · 11%", 0.11),
        ("Through · 13%", 0.13),
        ("Pair · 52%", 0.52),
        ("Late pair · 23%", 0.23),
    ]
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    lo, hi = np.searchsorted(events[:, 0], [r, r + 1])
    names = [role(k) for k in range(10)]
    cases, answers, rows = [], [], []
    for m, (name, cut) in enumerate(rules):
        eligible = opening
        metrics = ["drop", "late", "clean", "back", "answer", "through", "pair", "pair"]
        key = metrics[m]
        start = 2 if m == 2 else int(m in (1, 7))
        pair = collapse(z, i, law)[:, start:, :, :5].sum((1, 4))
        best = pair.reshape(n, 25).argmax(1)
        dst = best // 5 + 5 * (hero // 5)
        src = best % 5 + 5 * (dst < 5)
        mate = np.where(dst == hero, -1, hero)
        lag = t["lag"][i]
        if m >= 6:
            prob = pair[b, dst % 5, best % 5]
            ref = direct[b, start:, dst, best % 5].sum((1, 2))
            good = (t["source"][i] == src) & (t["victim"][i] == dst) & ((m == 6) | (lag >= 64))
        else:
            prob, ref = v[key], values(z, i, direct)[key]
            good = correct[key]
        ids = eligible[prob[eligible] >= cut]
        assert (z["live"][i[ids], dst[ids]] & z["live"][i[ids], src[ids]]).all()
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
                clean=int(correct["clean"][s].sum()),
                leader_win=int((d.win.to_numpy()[r[s]] == (hero[s] < 5)).sum()),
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

            label = "T" if k < 5 else "CT"
            other_side = "CT" if k < 5 else "T"
            title = f"{label} loses the lead"
            call = [
                title + ".",
                title + " after at least one second.",
                title + " after a second free of new gunfire.",
                title + " and gets it back first.",
                title + " and regains it as the equalizing shooter falls.",
                title + f" and {other_side} goes ahead first.",
                f"{role(a)} kills {role(c)} to erase the lead.",
                f"After at least a second, {role(a)} kills {role(c)} to erase the lead.",
            ][m]
            log = []
            at = z["tick"][u]
            limit = min(448, z["remaining"][u])
            seen = set()
            first_shot = True
            for _, tick, x1, y1, gun, event, _hp in sorted(events[lo[j] : hi[j]].tolist(), key=lambda v: v[1]):
                diff = tick - at
                if not 0 < diff <= limit:
                    continue
                if event == 2 and gun > 0 and (first_shot or x1 in close) and x1 not in seen:
                    first_shot = False
                    seen.add(x1)
                    log.append((diff, 0, f"{role(x1)} fires" if x1 >= 0 else "Gunfire"))
                if event == 1 and y1 >= 0:
                    log.append((diff, 2, f"{role(x1)} kills {role(y1)}" if x1 >= 0 else f"{role(y1)} falls"))
            if lag[j] <= 320:
                if correct["drop"][j]:
                    log.append((lag[j], 3, f"{label} loses the lead"))
                    if correct["back"][j]:
                        log.append((t["reply"][u], 4, f"{label} regains it"))
                    if correct["through"][j]:
                        log.append((t["reply"][u], 4, f"{other_side} goes ahead"))
                else:
                    log.append((lag[j], 3, f"{label} extends the lead first"))
            out = [f"+{tick / 64:.3f} s {what}" for tick, _, what in sorted(set(log))]
            if lag[j] > 320:
                out.append("No change in margin within five seconds")
            if correct["wait"][j]:
                out.append("No further change within two seconds of the tie")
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

            note = f"Direct {ref[j]:.1%} · Drop {v['drop'][j]:.1%} · Back {v['back'][j]:.1%}."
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
    table.to_csv(OUT / "sapphiredeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "sapphire.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
