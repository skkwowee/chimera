"""Quartz. Can they keep the 5v4?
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
from quartzscore16 import labels, panels, parts, read, targets, values
from salalbank16 import geometry
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Where is the next fight?", "Can they keep the 5v4?")
    s = s.replace(" involved · ", " falls · ").replace("+' die'", "+' scores'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
Freeze at the opening 5v4. Follow the team with five players through eight seconds or round end.
A tie or worse erases its lead. Recovery means getting ahead again, even briefly.
Resolve simultaneous deaths together. For tied victims use the lower slot.</p>
<p>Drop calls any loss of the lead. Late requires holding continuously for two seconds first.
Back requires a loss and a lead at the deadline. Answer also requires the equalizing shooter
to die on the first recovery tick. Brief requires a recovery followed by no lead at the deadline.</p>
<p>Rings mark the forecast pair for the first loss. Gold marks the opener if distinct.
Pair requires the two names. Ally calls a specific fallen teammate other than the opener,
regardless of who killed them. The other lists score the team outcome alone.
Lead is measured to the initial loss on correct calls.</p>
<p>For both teams, Falls identifies who dies when that side first loses ground relative to now.
Scores identifies who deals a gun kill when the other side first loses ground.
Compare Relay with Direct. Jasmine Finish estimates T win. Tracks cover two seconds.
The event log covers the full window with marked players' first shots and all deaths.</p>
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
    opening = panels(z, i)["opening"]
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

    _, law, y = parts(z, t, i, p)
    direct = parts(z, t, i, alt)[1]
    side = hero // 5
    truth = labels(y)
    v = values(law)
    risk = p[:, :, :240].reshape(n, 2, 5, 6, 8).sum((3, 4)).reshape(n, 10)
    roster = p[:, :, :240].reshape(n, 2, 5, 6, 8).sum((2, 4))[:, ::-1, :5].reshape(n, 10)
    rules = [
        ("Drop · 67%", 0.67),
        ("Late · 32%", 0.32),
        ("Back · 21%", 0.21),
        ("Answer · 14%", 0.14),
        ("Pair · 40%", 0.40),
        ("Ally · 24%", 0.24),
        ("Brief · 6%", 0.06),
    ]
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    lo, hi = np.searchsorted(events[:, 0], [r, r + 1])
    names = [role(k) for k in range(10)]
    cases, answers, rows = [], [], []
    for m, (name, cut) in enumerate(rules):
        eligible = opening
        metrics = ["drop", "late", "held", "payback", "drop", "drop", "temporary"]
        key = metrics[m]
        pair = law[:, :, :5].sum((3, 4))
        who = law.sum((2, 3, 4))
        if m == 5:
            who[b, hero % 5] = 0
            victim = who.argmax(1)
            gun = pair[b, victim].argmax(1)
        else:
            best = pair.reshape(n, 25).argmax(1)
            victim = best // 5
            gun = best % 5
        src = 5 * (1 - side) + gun
        dst = 5 * side + victim
        mate = np.where(dst == hero, -1, hero)
        lag = y["lag"]

        def chance(q, mode=m, metric=key, fall=victim, shoot=gun):
            if mode == 4:
                return q[b, fall, shoot].sum((1, 2))
            if mode == 5:
                return q[b, fall].sum((1, 2, 3))
            return values(q)[metric]

        prob, ref = chance(law), chance(direct)
        good = truth[key].copy()
        if m in (4, 5):
            good &= y["victim"] == dst
        if m == 4:
            good &= y["source"] == src
        yes = truth["drop"]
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
                lost=int(yes[take].sum()),
                restored=int(truth["recover"][take].sum()),
                ahead_again=int(truth["held"][take].sum()),
                opener_lost=int((y["victim"][take] == hero[take]).sum()),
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

            label = "T" if k < 5 else "CT"
            title = f"{label} loses its lead"
            call = [
                title + ".",
                title + " after holding it for over two seconds.",
                title + " but finishes the window ahead.",
                title + ", kills the equalizing shooter on recovery and finishes ahead.",
                f"{role(a)} kills {role(c)} to erase the lead.",
                f"{role(c)} falls as the lead disappears.",
                title + ", recovers, then finishes level or behind.",
            ][m]
            log = []
            at = z["tick"][u]
            limit = min(512, z["remaining"][u])
            seen = set()
            for _, tick, x1, y1, gun, event, _hp in sorted(events[lo[j] : hi[j]].tolist(), key=lambda v: v[1]):
                diff = tick - at
                if not 0 < diff <= limit:
                    continue
                if event == 2 and x1 in close and gun > 0 and x1 not in seen:
                    seen.add(x1)
                    log.append((diff, 0, f"{role(x1)} fires"))
                if event == 1 and y1 >= 0:
                    log.append((diff, 2, f"{role(x1)} kills {role(y1)}" if x1 >= 0 else f"{role(y1)} falls"))
            if yes[j]:
                log.append((lag[j], 3, f"{label} loses the lead"))
            if truth["recover"][j]:
                log.append((y["back"][j], 3, f"{label} back in front"))
            out = [f"+{tick / 64:.3f} s {what}" for tick, _, what in sorted(set(log))]
            ahead = not truth["down"][j]
            out.append(f"{label} ahead at deadline" if ahead else f"{label} level or behind at deadline")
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

            note = f"Direct {ref[j]:.1%} · Drop {v['drop'][j]:.1%} · Back {v['held'][j]:.1%}."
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
    table.to_csv(OUT / "quartzdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "quartz.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
