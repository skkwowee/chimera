"""Wavellite. Who gets interrupted?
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
from variscitescore16 import REV, K, V, unordered
from wavellitenet16 import OTHER
from wavellitescore16 import event as unpack
from wavellitescore16 import read, targets


def page():
    s = shell().replace("Where is the next fight?", "Who gets interrupted?")
    s = s.replace(" involved · ", " takes HP loss · ").replace("+' die'", "+' deals damage'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
Start at a gun kill. Watch the two marked players over the next five seconds.
Call the first opposing gun damage involving either. Other pairs can fight elsewhere.
Any other opponent involved on that first tick counts as an interruption.
Ties between different directed pairs on the same tick have no winner.</p>
<p>Fight names both players in either direction. Pair calls who deals the first damage.
Both require at least one second before either marked player next fires or exchanges gun damage.
Finish adds a kill by that shooter within two seconds of first damage. Safe also requires the shooter alive then.
The end of the round freezes the outcome. Review whether the fight had already started at the pause.</p>
<p>Quick requires damage before a second. Trade and Help allow any timing.
Trade requires the shooter to finish and then die to an opposing gun in that same two-second window.
Help requires a teammate to finish instead.
Cut off calls an interruption to the top Fight pairing and allows any timing.
Gold marks the original killer if distinct.
Early shots by other players are allowed.
Lead ends at either marked player's first discharge or opposing gun damage.</p>
<p>Each player’s percentages refer to involvement in the first damage with one second of warning.
Compare Contest with Direct. Jasmine Finish estimates T win. Tracks cover the first two seconds.
Reveal lists marked players’ first shots, the first damage and deaths through seven seconds.</p>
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
    i, p, _ = read(z, "strict", "contest")
    _, alt, _ = read(z, "strict", "direct")
    opening = np.arange(len(i))
    recent, post = contacts(z)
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

    rules = [
        ("Fight · 40%", 0.40),
        ("Pair · 25%", 0.25),
        ("Finish · 20%", 0.20),
        ("Safe · 18%", 0.18),
        ("Trade · 6%", 0.06),
        ("Help · 5%", 0.05),
        ("Quick · 75%", 0.75),
        ("Cut off · 75%", 0.75),
    ]

    def table(q):
        a = unpack(q)
        a = np.concatenate([a[:, :, :, 0], a[:, :, :, 1][:, REV[25:]]], 1).transpose(0, 2, 1, 3)
        pair = a[:, 2].sum(2)
        return [
            unordered(pair),
            pair,
            a[:, 2, :, 4:].sum(2),
            a[:, 2, :, 4],
            a[:, :, :, 6].sum(1),
            a[:, :, :, 2:4].sum((1, 3)),
            a[:, 0].sum(2),
            q[:, :, 42:44].sum(2),
        ]

    law = table(p)
    direct = table(alt)
    roster = law[1].reshape(-1, 10, 5).sum(2)
    risk = law[1][:, REV].reshape(-1, 10, 5).sum(2)
    assert max(roster.max(), risk.max()) <= 1.00001
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    lo, hi = np.searchsorted(events[:, 0], [r, r + 1])
    names = [role(k) for k in range(10)]
    cases, answers, rows = [], [], []
    for m, (name, cut) in enumerate(rules):
        eligible = opening
        best = law[0 if m == 7 else m].argmax(1)
        src = V[best]
        dst = K[best]
        mate = np.where((dst != hero) & (src != hero), hero, -1)
        pairslot = np.minimum(src, dst) * 5 + np.maximum(src, dst) % 5
        lag = t["lag"][i, pairslot]
        fate = t["end"][i, pairslot]
        phase = t["phase"][i, pairslot]
        clean = phase == 2
        edge = np.where(t["side"][i, pairslot] == 0, pairslot, REV[pairslot])
        targets_ok = [
            clean,
            clean,
            clean & (fate >= 4),
            clean & (fate == 4),
            fate == 6,
            (fate == 2) | (fate == 3),
            phase == 0,
            (phase == 3) | (phase == 4),
        ]
        prob = law[m][b, best]
        ref = direct[m][b, best]
        match = (edge == best) | ((m == 0) & (edge == REV[best]))
        good = targets_ok[m] & (match | (m == 7))
        ids = eligible[prob[eligible] >= cut]
        assert (z["live"][i[ids], dst[ids]] & z["live"][i[ids], src[ids]]).all()
        take = ids[first(r[ids], z["tick"][i[ids]], prob[ids])]
        take = take[np.argsort(-prob[take], kind="stable")]
        s = take[good[take]]
        lead = t["lead"][i[s], pairslot[s]]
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
                damage=float(np.median(lag[s]) / 64),
                quiet_hits=int((~(recent[i[s], src[s]] | recent[i[s], dst[s]])).sum()),
                global_quiet=int((post[i[s]].min(1) >= 64).sum()),
                interrupted=int(np.isin(phase[take], [3, 4]).sum()),
                kills=int(((fate[s] >= 4) & (fate[s] < 7)).sum()),
                safe=int((fate[s] == 4).sum()),
                traded=int((fate[s] == 6).sum()),
                attack_win=int((d.win.to_numpy()[r[s]] == (V[edge[s]] < 5)).sum()) if m != 7 else -1,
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

            call = [
                f"{role(a)} and {role(c)} meet first with a second of warning.",
                f"{role(a)} damages {role(c)} first with a second of warning.",
                f"{role(a)} hurts then kills {role(c)} with a second before contact.",
                f"{role(a)} hurts then kills {role(c)} and survives, with a second before contact.",
                f"{role(a)} hurts then kills {role(c)} and gets traded.",
                f"{role(a)} hurts {role(c)} and an ally finishes.",
                f"{role(a)} hurts {role(c)} first in under a second.",
                f"Another opponent interrupts {role(a)} and {role(c)}.",
            ][m]
            log = []
            at = z["tick"][u]
            limit = min(448, z["remaining"][u])
            seen = set()
            for _, tick, x1, y1, gun, event, _hp in sorted(events[lo[j] : hi[j]].tolist(), key=lambda v: v[1]):
                diff = tick - at
                if not 0 < diff <= limit:
                    continue
                if event == 2 and x1 in close and gun > 0 and x1 not in seen:
                    seen.add(x1)
                    log.append((diff, 0, f"{role(x1)} fires"))
                if (
                    event == 0
                    and gun > 0
                    and x1 >= 0
                    and y1 >= 0
                    and x1 // 5 != y1 // 5
                    and _hp > 0
                    and diff <= 320
                    and diff == lag[j]
                    and (x1 in (a, c) or y1 in (a, c))
                ):
                    log.append((diff, 1, f"{role(x1)} damages {role(y1)}"))
                if event == 1 and y1 >= 0:
                    log.append((diff, 2, f"{role(x1)} kills {role(y1)}" if x1 >= 0 else f"{role(y1)} falls"))
            out = [f"+{tick / 64:.3f} s {what}" for tick, _, what in sorted(set(log))]
            if lag[j] > 320:
                out.append("No opposing gun damage involving either in five seconds")
            elif phase[j] == 5:
                out.append("Both directions on the same tick")
            elif phase[j] in (3, 4):
                out.append("An outside opponent interrupts the pair")
            else:
                out.append(f"First damage pair had {t['lead'][u, pairslot[j]] / 64:.3f} s until shot or damage")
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

            slots = OTHER[pairslot[j]]
            valid = t["valid"][u, slots]
            if valid.any():
                slots = slots[valid]
                other_p = unpack(p[j : j + 1])[0, slots].sum((1, 2, 3))
                alt_slot = slots[other_p.argmax()]
                compare = f"Other pairing to watch {role(V[alt_slot])} and {role(K[alt_slot])}."
            else:
                compare = "Last two alive."
            note = f"Direct {ref[j]:.1%} · Interruption {law[7][j, pairslot[j]]:.1%} · " + compare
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
    table.to_csv(OUT / "wavellitedeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "wavellite.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
