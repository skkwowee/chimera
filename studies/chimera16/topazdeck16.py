"""Topaz. Can you call both kills?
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
from sapphirescore16 import names as shooters
from sapphirescore16 import panels, truth, unpack
from scipy.spatial.distance import cdist
from tarndeck16 import role
from topazscore16 import REPEAT, TRADE, read, slices, sums, targets
from topazscore16 import observed as labels


def page():
    s = shell().replace("Where is the next fight?", "Can you call both kills?")
    s = s.replace(" involved · ", " falls · ").replace("+' die'", "+' scores'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
Start when a gun kill puts one side ahead by one. For a hit, the next change in numbers must be an equalizing
gun kill within five seconds. The next change after that must be another gun kill within two seconds.
Each change must be a single opposing gun death. Other outcomes count as misses.</p>
<p>Recover calls the original leader getting ahead again. Trade requires killing the equalizer, Elsewhere
means killing a different opponent. Repeat calls the equalizing player scoring twice. Partner calls a teammate
putting that side ahead. These five lists require the sequence but allow any names in the given roles.</p>
<p>Both and Sweep require all the names in order. Reply requires the second pair and Helper only the
shooter who gets the lead back. Rings identify the second pair in a likely sequence.
Gold marks the predicted first casualty. Lead is measured to the first kill of the two.</p>
<p>Compare Link with Separate for the same call. Falls and Scores show probabilities of the first casualty
and gun shooter across both sides. Jasmine Finish estimates T win. Tracks cover two seconds.
The seven-second log follows the first shot, selected players’ first shots and all deaths.</p>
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
    i, p, _, pair = read(z, "strict", "link")
    _, _, _, alt = read(z, "strict", "separate")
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
    correct = truth(z, t, i)
    actual = labels(z, t, i)
    xx, yy = slices(z, i, pair)
    xx2, yy2 = slices(z, i, alt)
    del pair, alt
    v = sums(xx, yy)
    refvalues = sums(xx2, yy2)
    risk = law.sum((1, 3, 4))
    roster = shooters(law)
    rules = [
        ("Recover · 18%", 0.18),
        ("Trade · 13%", 0.13),
        ("Elsewhere · 7%", 0.07),
        ("Repeat · 9%", 0.09),
        ("Partner · 7%", 0.07),
        ("Both · 7%", 0.07),
        ("Reply · 8%", 0.08),
        ("Helper · 9%", 0.09),
        ("Sweep · 5%", 0.05),
    ]
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    lo, hi = np.searchsorted(events[:, 0], [r, r + 1])
    names = [role(k) for k in range(10)]
    cases, answers, rows = [], [], []
    for m, (name, cut) in enumerate(rules):
        eligible = opening
        key = ["recover", "trade", "other", "repeat", "ally", "recover", "recover", "recover", "through"][m]
        extended = m in (3, 4, 8)
        p0, p1 = (yy, yy2) if extended else (xx, xx2)
        kinds = {"trade": TRADE, "other": ~TRADE, "repeat": REPEAT, "ally": ~REPEAT}
        table = p0 * kinds.get(key, 1)
        best = table.reshape(n, 625).argmax(1)
        x1, x2 = best // 25, best % 25
        good = actual[key].copy()
        if m < 5:
            prob, ref = v[key], refvalues[key]
        elif m == 6:
            x2 = table.sum(1).argmax(1)
            x1 = table[b, :, x2].argmax(1)
            prob = p0[b, :, x2].sum(1)
            ref = p1[b, :, x2].sum(1)
            good &= actual["second"] == x2
        elif m == 7:
            helper = table.sum(1).reshape(n, 5, 5).sum(1).argmax(1)
            sub = table.reshape(n, 25, 5, 5)[b, :, :, helper].reshape(n, -1)
            pick = sub.argmax(1)
            x1 = pick // 5
            x2 = 5 * (pick % 5) + helper
            prob = sub.sum(1)
            ref = p1.reshape(n, 25, 5, 5)[b, :, :, helper].sum((1, 2))
            good &= actual["second"] % 5 == helper
        else:
            prob, ref = p0[b, x1, x2], p1[b, x1, x2]
            good &= (actual["first"] == x1) & (actual["second"] == x2)
        own = hero // 5
        mate = 5 * own + x1 // 5
        equalizer = 5 * (1 - own) + x1 % 5
        dst = 5 * (own if extended else 1 - own) + x2 // 5
        src = 5 * (1 - dst // 5) + x2 % 5
        lag = t["lag"][i]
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
                separate=float(ref[take].mean()),
                second=float(np.median(t["reply"][i[s]]) / 64),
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
            eq = int(equalizer[j])
            close = list(dict.fromkeys([a, c, third, eq, k]))
            assert live[close].all() and third not in (a, c)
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
            line = f"{role(eq)} kills {role(third)}, then {role(a)} kills {role(c)}."
            call = [
                f"{label} gets the lead back.",
                f"{label} gets it back by killing the equalizer.",
                f"{label} gets it back by killing another opponent.",
                f"One {other_side} player scores both kills.",
                f"Two different {other_side} players score.",
                line,
                f"{role(a)} kills {role(c)} to get the lead back.",
                f"{role(a)} gets the lead back.",
                line,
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

            note = f"Separate {ref[j]:.1%} · Possible sequence · {line}"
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
    table.to_csv(OUT / "topazdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "topaz.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
