"""Zeolite. Who breaks the silence?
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
from heatherscore16 import OUT, bootstrap, development
from salalbank16 import geometry
from scipy.spatial.distance import cdist
from tarndeck16 import role
from unakitescore16 import contacts
from yarrowbank16 import source
from zeolitenet16 import SIZE
from zeolitescore16 import K, V, load, read, summaries, targets, truth


def page():
    s = shell().replace("Where is the next fight?", "Who breaks the silence?")
    s = s.replace(" involved · ", " fires by 1 s · ").replace("+' die'", "+' lands team’s first hit'")
    s = s.replace('max="16" value="16" id="post"', 'max="12" value="12" id="post"')
    s = s.replace("el('post').value=16", "el('post').value=12").replace("after kill", "after pause")
    s = s.replace("AFTER KILL", "AFTER PAUSE").replace("'Kill'", "'Pause'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
Pause half a second after the kill. Name the shooter and victim of one side’s
first opposing firearm damage within five seconds. A tied first tick with distinct pairs misses.
Their opponents may shoot or hurt someone earlier. Each roster row estimates firing
before one second and landing that side’s first damage within five seconds.</p>
<p>Quiet means nobody on the shooter’s team fires before a second and the damage comes at one
second or later. Finish requires Quiet plus that shooter killing that victim by damage +2 s.
Safe also requires the shooter to survive to that deadline. Busy means at least two
players from the shooter’s team fire before one second. Repeat means the named player fires
before a second but only deals their team’s first damage at one second or later.</p>
<p>Quick requires damage before a second. Trade allows any timing and requires the shooter
to finish and then die to an opposing gun by damage +2 s. Round end freezes outcomes.
Compare Squad with Parallel. T win goes from the original kill estimate to a half-second
update using HP changes and changes in projected contacts. Both are spectator forecasts.</p>
<p>Gold marks the original killer if distinct. Lead ends at the first shot on either side or
any opposing firearm damage. Review the first 1.5 seconds of movement and seven seconds of deaths.</p>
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
    i, p = read(z, "strict", "squad")
    _, alt = read(z, "strict", "parallel")
    opening = np.arange(len(i))
    recent, _ = contacts(z)
    orig, _ = source()
    raw = grid(orig)
    x = np.concatenate([raw[:, [3, 5, 6]], raw[:, 7:]], axis=1)
    np.testing.assert_array_equal(x[:, :4], z["past"])
    g = geometry(z["frame"], x[:, :4], np.arange(len(x)), z["seconds"][:, None] + OFF[:4] / 64)
    with np.load(OUT / "zeolitevalue-strict-local.npz") as f:
        np.testing.assert_array_equal(f["idx"], i)
        win = f["both"]
        prior = f["base"]
        assert np.isfinite(win).all()
    n = len(i)
    hero = z["i"][i]
    r = z["r"][i]
    b = np.arange(n)

    rules = [
        ("Quiet · 20%", 0.20),
        ("Finish · 15%", 0.15),
        ("Safe · 12%", 0.12),
        ("Busy · 15%", 0.15),
        ("Repeat · 10%", 0.10),
        ("Quick · 55%", 0.55),
        ("Trade · 6%", 0.06),
    ]

    def table(q):
        state = summaries(q)
        return [
            a.reshape(n, 50)
            for a in [
                state["quiet"],
                state["quiet_full"][:, :, :, 4:].sum(3),
                state["quiet_safe"],
                state["busy"],
                state["already"],
                state["early"],
                state["trade"],
            ]
        ]

    law = table(p)
    direct = table(alt)
    actual = table(truth(z, t, i))
    roster = summaries(p)["first"].reshape(n, 10, 5).sum(2)
    risk = summaries(p)["member"].reshape(n, 10)
    first_act = t["activity"][i].min(1)
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    lo, hi = np.searchsorted(events[:, 0], [r, r + 1])
    names = [role(k) for k in range(10)]
    cases, answers, rows = [], [], []
    for m, (name, cut) in enumerate(rules):
        eligible = opening
        best = law[m].argmax(1)
        src = V[best]
        dst = K[best]
        mate = np.where((dst != hero) & (src != hero), hero, -1)
        side = src // 5
        lag = t["lag"][i, side]
        code = t["code"][i, side]
        edge = 25 * side + code // 7 % 25
        fate = code % 7
        prob = law[m][b, best]
        ref = direct[m][b, best]
        good = actual[m][b, best] > 0
        assert (edge[good] == best[good]).all()
        ids = eligible[prob[eligible] >= cut]
        assert (z["live"][i[ids], dst[ids]] & z["live"][i[ids], src[ids]]).all()
        take = ids[first(r[ids], z["tick"][i[ids]], prob[ids])]
        take = take[np.argsort(-prob[take], kind="stable")]
        s = take[good[take]]
        lead = first_act[s]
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
                side_one=int((t["activity"][i[s], side[s]] >= 64).sum()),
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
                f"{role(a)} hits {role(c)} first"
                + [
                    " after a quiet second.",
                    " after a quiet second and finishes.",
                    " after a quiet second, finishes and survives.",
                    " with at least two on that side firing before a second.",
                    " after a second despite firing earlier.",
                    " within the first second.",
                    ", finishes and is traded.",
                ][m]
            )
            log = []
            at = z["tick"][u]
            limit = min(448, z["remaining"][u])
            seen = set()
            for _, tick, x1, y1, gun, event, _hp in sorted(events[lo[j] : hi[j]].tolist(), key=lambda v: v[1]):
                diff = tick - at
                if not 0 < diff <= limit:
                    continue
                if event == 2 and x1 >= 0 and gun > 0 and x1 not in seen:
                    seen.add(x1)
                    log.append((diff, 0, f"{role(x1)} fires"))
                if event == 1 and y1 >= 0:
                    log.append((diff, 2, f"{role(x1)} kills {role(y1)}" if x1 >= 0 else f"{role(y1)} falls"))
            if code[j] < 350:
                e = edge[j]
                log.append((lag[j], 1, f"{role(V[e])} damages {role(K[e])} for the first damage by that side"))
            out = [f"+{tick / 64:.3f} s {what}" for tick, _, what in sorted(set(log))]
            out.append(f"Team shooters before a second · {SIZE[t['pattern'][u, side[j]]]}")
            if code[j] == 350:
                out.append("No unique first damage dealt by that side within five seconds")
            else:
                out.append(f"{first_act[j] / 64:.3f} s before any shot or opposing gun damage")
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
            end = np.where(observed[:, :, 5] > 0, np.arange(13), -1).max(1)
            assert np.array_equal(end >= 0, live)
            for f in range(1, 13):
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

            note = f"Parallel {ref[j]:.1%} · Quiet pair {law[0][j, best[j]]:.1%} · Quick pair {law[5][j, best[j]]:.1%}."
            plant = "Planted" if z["plant"][u] else "Before plant"
            value = f"{plant} · T win at kill {prior[j]:.1%} → now {win[j]:.1%}."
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
    table.to_csv(OUT / "zeolitedeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "zeolite.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
