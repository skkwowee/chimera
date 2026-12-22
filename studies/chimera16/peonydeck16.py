"""Peony. Will the trader get out?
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
from peonyscore16 import breakdown, masks, read, targets, unpack
from salalbank16 import geometry
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Where is the next fight?", "Who survives the trade?")
    s = s.replace(" involved · ", " kill · ").replace("+' die'", "+' then fall'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
The ringed teammate had no firearm discharge or opposing gun damage exchange over the past half second.
The extra gold ring marks the most likely source of counterfire if there is a candidate.
Forecasts use both teams frozen at the kill.</p>
<p>Trade means the marked teammate's first opposing gun kill is the original killer within three seconds.
After the trade, restart the clock for two seconds or until the round ends. Counterfire means incoming gun damage
from another opponent after the trade tick. A same-tick death still counts. Tied enemies use lower slots.</p>
<p>Clean requires two full seconds alive without counterfire. Fall requires a death in the new window.
Hit requires counterfire. Name also identifies who hits the trader first. Late safe requires at least
one second before the trade and survival through the new deadline. Short requires an early round end,
survival and no counterfire. Every list requires a trade.</p>
<p>Lead runs to the trade. Roster estimates cover any first gun kill and the joint chance of that kill
and a subsequent death. Compare Chase with Direct. T win uses Jasmine Finish.
Tracks cover two seconds. The log shows first shots and deaths through three seconds or,
if there is a trade, through its deadline. It also shows the first counterfire on the trader.</p>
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
    i, p, _ = read(z, "strict", "chase")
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

    def table(q):
        law, role = unpack(z, i, q)
        p = breakdown(role)
        kinds = role[..., :20].reshape(-1, 10, 2, 5, 2, 2)
        named = kinds.sum((2, 4, 5))
        late = role[:, :, 1]
        alive = late[..., :20:2].sum(-1) + late[..., 20:22].sum(-1)
        return [p["trade"], p["clean"], p["punished"], p["exposed"], named.max(2), alive, p["early_end"]], named

    (credit, named), (parallel, named_ref) = map(table, (p, alt))
    law = breakdown(unpack(z, i, p)[0].sum(2))
    risk = law["trade"]
    roster = law["punished"]
    rules = [
        ("Trade · 55%", 0.55),
        ("Clean · 41%", 0.41),
        ("Fall · 11%", 0.11),
        ("Hit · 15%", 0.15),
        ("Name · 12%", 0.12),
        ("Late safe · 22%", 0.22),
        ("Short · 10%", 0.10),
    ]
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    lo, hi = np.searchsorted(events[:, 0], [r, r + 1])
    names = [role(k) for k in range(10)]
    cases, answers, rows = [], [], []
    for m, (name, cut) in enumerate(rules):
        eligible = b[silent.any(1)]
        src = hero
        dst = np.where(silent, credit[m], -1).argmax(1)
        prob = credit[m][b, dst]
        ref = parallel[m][b, dst]
        source = named[b, dst].argmax(1)
        mate = np.where(named[b, dst, source] > 0, source + 5 * (hero // 5), -1)
        if m == 4:
            ref = named_ref[b, dst, source]
        lag = t["lag"][i, dst]
        yes = t["valid"][i, dst]
        challenge = yes & (t["mark"][i, dst] == hero)
        status = t["state"][i, dst]
        fallen = t["death"][i, dst] <= 320
        answer = t["answer"][i, dst]
        safe = challenge & ~fallen
        good = (
            challenge & [yes, status == 20, fallen, answer < 10, answer == mate, (lag >= 64) & ~fallen, status == 21][m]
        )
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
                trades=int(challenge[take].sum()),
                safe=int(safe[take].sum()),
                counter=int((challenge[take] & (answer[take] < 10)).sum()),
                named=int((challenge[take] & (answer[take] == mate[take])).sum()),
                dead=int((challenge[take] & fallen[take]).sum()),
                side_win=int((d.win.to_numpy()[r[s]] == (dst[s] < 5)).sum()),
            )
        )
        assert (mate[take] != hero[take]).all()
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

            title = f"{role(c)} trades {role(a)}"
            forecast = role(third) if third >= 0 else "No rival"
            call = [
                title + ".",
                title + " and stays clear for two seconds.",
                title + " and dies within two seconds.",
                title + " and takes counterfire.",
                title + f". {forecast} hits {role(c)} first after the trade.",
                title + " after at least one second and survives.",
                title + " and stays clear until an early round end.",
            ][m]
            log = []
            at = z["tick"][u]
            limit = min((lag[j] + 128 if challenge[j] else 192), z["remaining"][u])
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
            if challenge[j] and answer[j] < 10:
                log.append((lag[j] + t["delay"][u, c], 1, f"{role(answer[j])} hits {role(c)}"))
            out = [f"+{tick / 64:.3f} s {what}" for tick, _, what in sorted(set(log))]
            if challenge[j]:
                state = "died" if fallen[j] else ("alive at early end" if t["short"][u, c] else "alive at two seconds")
                out.append(f"{role(c)} {state}")
            else:
                out.append(f"No qualifying trade by {role(c)}")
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

            note = f"Direct {ref[j]:.1%} · Trade {credit[0][j, c]:.1%} · Trade then hit {credit[3][j, c]:.1%}."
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
    table.to_csv(OUT / "peonydeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "peony.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
