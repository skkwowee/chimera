"""Beryl. Which angle opens next?
One first call per round per list. Only the reveal uses actual
subsequent kills, survival and T win. Both teams visible.
"""

import json

import numpy as np
import pandas as pd
from almandinenet16 import K, V
from balsadeck16 import screen
from berylnet16 import rays
from berylopen16 import BANK
from berylscore16 import load, read, targets
from cedarview16 import first
from dahliabank16 import REV
from dahliadeck16 import page as shell
from dahliagrid16 import OFF, grid
from heatherscore16 import OUT, bootstrap, development
from salalbank16 import geometry
from scipy.spatial.distance import cdist
from tarndeck16 import role
from unakitescore16 import contacts
from yarrowbank16 import source
from yarrowscore16 import tasks, truth


def page():
    s = shell().replace("Where is the next fight?", "Which angle opens next?")
    s = s.replace(" involved · ", " takes first · ").replace("+' die'", "+' deals first'")
    s = s.replace('max="16" value="16" id="post"', 'max="8" value="8" id="post"')
    s = s.replace("el('post').value=16", "el('post').value=8").replace("after kill", "after pause")
    s = s.replace("AFTER KILL", "AFTER PAUSE").replace("'Kill'", "'Pause'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
Pause one second after a kill with all remaining players still alive.
Filter for pairs with no clear line in either direction now, projected to gain one
within a second if both players maintain their last quarter-second of motion.
Projections clip against walls and freeze smoke. Follow the first named player.
Forecast that player’s first exchange of opposing gun damage
in the next two seconds. A tie between distinct pairs misses. The other player can already be fighting.</p>
<p>Turn requires a 12–150 degree yaw change over the next half second toward the side of the
marked opponent’s bearing at the pause, originally 20–150 degrees off centre.
Contact must follow that half second. Attack adds dealing the damage and Exposed adds taking it.
Turning toward a side does not establish visibility, attention or intent.</p>
<p>Late requires contact after half a second without a turn requirement.
Finish adds the first player dealing the damage and killing that opponent within two more seconds.
Safe adds survival to that deadline. Quick allows contact either way within half a second.
Outcomes freeze at round end. Each roster row estimates dealing or taking damage first within two seconds.</p>
<p>Gold marks the original killer when distinct. Compare projected movement with Static, which repeats the current ray.
Read T win from left to right at the kill, half a second later and at the pause. Lead ends when either marked player
fires or exchanges gun damage. Review the first second of tracks and four seconds of deaths.</p>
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
    i, p, _ = read(z, "strict", "pivot")
    _, alt, _ = read(z, "strict", "static")
    opening = np.arange(len(i))
    recent, _ = contacts(z)
    orig, _ = source()
    raw = grid(orig)
    x = np.concatenate([raw[:, [7, 9, 10]], raw[:, 11:]], axis=1)
    np.testing.assert_array_equal(x[:, :4], z["past"])
    g = geometry(z["frame"], x[:, :4], np.arange(len(x)), z["seconds"][:, None] + OFF[:4] / 64)
    with np.load(OUT / "almandinevalue-strict-local.npz") as f:
        np.testing.assert_array_equal(f["idx"], i)
        np.testing.assert_array_equal(f["kills"], z["kills"][i])
        prior, previous = f["base"], f["previous"]
    with np.load(OUT / "berylprice-strict-local.npz") as f:
        np.testing.assert_array_equal(f["idx"], i)
        win = f["pivot"]
    with np.load(BANK) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        view = f["view"][i]
    line = rays(z)[i, :, :5, 0].astype(bool)
    mid = line | line[:, REV]
    chosen = ~mid[:, :, 0] & mid[:, :, 1:].any(2)
    delay_open = mid.argmax(2) / 4
    print("candidate rows", chosen.any(1).sum(), "of", len(i), flush=True)
    n = len(i)
    hero = z["i"][i]
    r = z["r"][i]
    b = np.arange(n)

    rules = [
        ("Turn · 6%", 0.06),
        ("Attack · 4%", 0.04),
        ("Exposed · 4%", 0.04),
        ("Late · 30%", 0.30),
        ("Finish · 12%", 0.12),
        ("Safe · 10%", 0.10),
        ("Quick · 45%", 0.45),
    ]

    def table(q):
        state = tasks(z, i, q)
        toward = state["toward"]
        delay = state["late"]
        return [
            a.reshape(n, 50)
            for a in [
                toward.sum(2),
                toward[:, :, 0],
                toward[:, :, 1],
                delay.sum((2, 4)),
                delay[:, :, 0, :, 4:].sum(3),
                delay[:, :, 0, :, 4],
                state["early"].sum((2, 4)),
            ]
        ]

    law = table(p)
    direct = table(alt)
    actual = table(np.eye(283, dtype="f")[truth(z, t, i)])
    allhp = tasks(z, i, p)["any"].sum((3, 4))
    roster, risk = allhp[:, :, 0], allhp[:, :, 1]
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    lo, hi = np.searchsorted(events[:, 0], [r, r + 1])
    names = [role(k) for k in range(10)]
    cases, answers, rows = [], [], []
    for m, (name, cut) in enumerate(rules):
        eligible = opening[chosen.any(1)]
        best = np.where(chosen, law[m], -1).argmax(1)
        src = V[best]
        dst = K[best]
        mate = np.where((dst != hero) & (src != hero), hero, -1)
        lag = t["lag"][i, src]
        code = t["code"][i, src]
        partner = 5 * (src < 5) + code // 7 % 5
        dealt = code // 35 % 2 == 0
        edge = np.where(dealt, src * 5 + partner % 5, partner * 5 + src % 5)
        fate = code % 7
        prob = law[m][b, best]
        ref = direct[m][b, best]
        good = actual[m][b, best] > 0
        assert (partner[good] == dst[good]).all()
        ids = eligible[prob[eligible] >= cut]
        assert (z["live"][i[ids], dst[ids]] & z["live"][i[ids], src[ids]]).all()
        take = ids[first(r[ids], z["tick"][i[ids]], prob[ids])]
        take = take[np.argsort(-prob[take], kind="stable")]
        s = take[good[take]]
        lead = np.minimum.reduce([lag[s], t["shots"][i[s], src[s]], t["shots"][i[s], dst[s]], t["lag"][i[s], dst[s]]])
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
                static=float(ref[take].mean()),
                projected=float(np.median(delay_open[take, best[take]])),
                screens=int((view[take, best[take]] | view[take, REV[best[take]]]).any(1).sum()),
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
                f"{role(a)} "
                + [
                    f"turns toward {role(c)}’s side and exchanges damage.",
                    f"turns toward {role(c)}’s side and hits first.",
                    f"turns toward {role(c)}’s side and gets hit first.",
                    f"exchanges damage with {role(c)} after half a second.",
                    f"damages and finishes {role(c)} after half a second.",
                    f"damages and finishes {role(c)} after half a second and survives.",
                    f"exchanges damage with {role(c)} within half a second.",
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
                log.append((lag[j], 1, f"{role(V[e])} damages {role(K[e])} in {role(a)}’s first exchange"))
            out = [f"+{tick / 64:.3f} s {what}" for tick, _, what in sorted(set(log))]
            for edge_id, who in [(best[j], a), (REV[best[j]], c)]:
                samples = np.flatnonzero(view[j, edge_id])
                if len(samples):
                    out.append(f"Estimated screen for {role(who)} at +{(samples[0] + 1) / 8:.3f} s")
                else:
                    out.append(f"No estimated screen for {role(who)} on four samples through +0.5 s")
            yaw = ["right", "no qualifying turn", "left"][z["turn"][u, a]]
            out.append(f"{role(a)} at +.5 s · {yaw}")
            if code[j] == 140:
                out.append("No unique first exchange for the focal player in two seconds")
            else:
                delay = min(lag[j], t["shots"][u, a], t["shots"][u, c], t["lag"][u, c]) / 64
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
            end = np.where(observed[:, :, 5] > 0, np.arange(9), -1).max(1)
            assert np.array_equal(end >= 0, live)
            for f in range(1, 9):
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
                f"Line +{delay_open[j, best[j]]:.2f} s · Static {ref[j]:.1%} · Late {law[3][j, best[j]]:.1%} · "
                f"Quick with this opponent {law[6][j, best[j]]:.1%}."
            )
            plant = "Planted" if z["plant"][u] else "Before plant"
            value = f"{plant} · T win {prior[j]:.1%} → {previous[j]:.1%} → {win[j]:.1%}."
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
    table.to_csv(OUT / "beryldeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "beryl.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
