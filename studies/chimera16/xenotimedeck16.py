"""Xenotime. Who gets to the rival first?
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
from scipy.spatial.distance import cdist
from tarndeck16 import role
from unakitescore16 import contacts
from xenotimenet16 import K, V
from xenotimescore16 import focus, read, roles, targets


def page():
    s = shell().replace("Where is the next fight?", "Who gets to the rival first?")
    s = s.replace(" involved · ", " takes first · ").replace("+' die'", "+' deals first'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
After a gun kill, pick one surviving rival by current and projected pressure on the killer.
Name which teammate of that killer will hurt the selected rival first.
Use the rival’s first exchange of opposing firearm damage within two seconds.
If the rival deals damage first, the original killer hits them first, there is no exchange,
or different pairs tie, the call misses. Other players may be fighting elsewhere.</p>
<p>Late requires a half second before that exchange. Quick requires less.
Finish requires the predicted ally to get the kill by damage +2 s. Safe adds survival to that deadline.
Trade requires an opposing gun kill of the finisher after the finish by the same deadline.
Help requires a teammate of the predicted ally to finish instead. Round end freezes outcomes.</p>
<p>Gold marks the original killer. Leads end with the first new shot or gun damage involving
either marked opponent. Each roster row forecasts dealing or taking damage in that player’s
own first exchange. Compare React with Direct. Jasmine Finish estimates T win.
Reveal shows two seconds of movement, first shots and deaths through four seconds.</p>
<p>Eye estimates a sightline after smoke and flash checks.
Gun and Step mark nearby demo events with no other friendly source in range in the same bin.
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
    _, foc = focus(z, t)
    i, p, _ = read(z, "strict", "react")
    _, alt, _ = read(z, "strict", "direct")
    opening = np.flatnonzero(foc["eligible"][i])
    recent, _ = contacts(z)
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

    rival = foc["b"][i]
    code = t["code"][i, rival]
    partner = 5 * (hero // 5) + code // 7 % 5
    harmed = code // 35 % 2 == 1
    edge = np.where(harmed, partner * 5 + rival % 5, rival * 5 + partner % 5)
    fate = code % 7
    lag = t["lag"][i, rival]
    rules = [
        ("Ally · 20%", 0.20),
        ("Late · 15%", 0.15),
        ("Finish · 20%", 0.20),
        ("Safe · 20%", 0.20),
        ("Trade · 3%", 0.03),
        ("Help · 5%", 0.05),
        ("Quick · 30%", 0.30),
    ]

    def table(q):
        a = roles(z, foc, i, q)
        return [
            a.sum((1, 3)),
            a[:, 1].sum(2),
            a[:, :, :, 4:].sum((1, 3)),
            a[:, :, :, 4].sum(1),
            a[:, :, :, 6].sum(1),
            a[:, :, :, 2:4].sum((1, 3)),
            a[:, 0].sum(2),
        ]

    law = table(p)
    direct = table(alt)
    roster = p[:, :, :, 0].sum((2, 3, 4))
    risk = p[:, :, :, 1].sum((2, 3, 4))
    targets_ok = [lag > 0, lag >= 32, fate >= 4, fate == 4, fate == 6, (fate == 2) | (fate == 3), lag < 32]
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    lo, hi = np.searchsorted(events[:, 0], [r, r + 1])
    names = [role(k) for k in range(10)]
    cases, answers, rows = [], [], []
    for m, (name, cut) in enumerate(rules):
        eligible = opening
        best = law[m].argmax(1)
        src = 5 * (hero // 5) + best
        dst = rival
        mate = hero
        prob = law[m][b, best]
        ref = direct[m][b, best]
        good = targets_ok[m] & foc["y"][i] & (partner == src)
        assert not (good & (edge != src * 5 + dst % 5)).any()
        ids = eligible[prob[eligible] >= cut]
        assert (z["live"][i[ids], dst[ids]] & z["live"][i[ids], src[ids]]).all()
        take = ids[first(r[ids], z["tick"][i[ids]], prob[ids])]
        take = take[np.argsort(-prob[take], kind="stable")]
        s = take[good[take]]
        lead = np.minimum.reduce([lag[s], t["shots"][i[s], src[s]], t["shots"][i[s], dst[s]], t["lag"][i[s], src[s]]])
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
                half=int((lead >= 32).sum()),
                one=int((lead >= 64).sum()),
                direct=float(ref[take].mean()),
                damage=float(np.median(lag[s]) / 64),
                quiet_hits=int((~(recent[i[s], src[s]] | recent[i[s], dst[s]])).sum()),
                kills=int((fate[s] >= 4).sum()),
                safe=int((fate[s] == 4).sum()),
                traded=int((fate[s] == 6).sum()),
                attack_win=int((d.win.to_numpy()[r[s]] == (V[edge[s]] < 5)).sum()),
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

            call = (
                f"{role(a)} hurts {role(c)} first"
                + [
                    ".",
                    " after at least half a second.",
                    " and finishes.",
                    ", finishes and survives.",
                    ", finishes and gets traded.",
                    ", then a teammate finishes.",
                    " before half a second.",
                ][m]
            )
            log = []
            at = z["tick"][u]
            limit = min(256, z["remaining"][u])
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
            if code[j] < 140:
                e = edge[j]
                log.append((lag[j], 1, f"{role(V[e])} damages {role(K[e])} in {role(c)}’s first exchange"))
            out = [f"+{tick / 64:.3f} s {what}" for tick, _, what in sorted(set(log))]
            if code[j] == 140:
                out.append("No unique first exchange for the rival within two seconds")
            else:
                delay = min(lag[j], t["shots"][u, a], t["shots"][u, c], t["lag"][u, a]) / 64
                out.append(f"Marked players had {delay:.3f} s before a shot or damage")
                out.append(
                    [
                        "No gun conversion, shooter alive",
                        "No gun conversion, shooter dead",
                        "Ally converts, shooter alive",
                        "Ally converts, shooter dead",
                        "Shooter converts and survives",
                        "Shooter converts and dies",
                        "Shooter converts and is traded",
                    ][fate[j]]
                    + " by damage +2 s or round end"
                )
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

            note = (
                f"Direct {ref[j]:.1%} · Any killer’s teammate first {law[0][j].sum():.1%} · "
                f"After half a second {law[1][j].sum():.1%}."
            )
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
    table.to_csv(OUT / "xenotimedeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "xenotime.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
