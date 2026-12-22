"""Unakite. What changed at the tie?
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
from rubyscore16 import names as shooters
from rubyscore16 import targets, truth, unpack, values
from salalbank16 import geometry
from scipy.spatial.distance import cdist
from tarndeck16 import role
from unakitescore16 import contacts, previous, read


def page():
    s = shell().replace("Where is the next fight?", "What changed at the tie?")
    s = s.replace(" involved · ", " falls · ").replace("+' die'", "+' scores'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
Freeze at an equalizer within five seconds of a one-player lead. Forecast the first lead in the next two seconds.
Deaths on the same tick count together. The end of the round freezes the count.</p>
<p>Regain means the former leader gets ahead first. Swing means the equalizing team goes ahead first.
Late requires a regain between one and two seconds, excluding exactly one.
Hold requires a regain and a lead at two seconds.
Both requires a regain and a lead at both two and eight seconds. A lead can disappear in between.</p>
<p>Rings mark the most likely gun kill that breaks the tie. Gold marks the equalizer if distinct.
Pair and Revised require both names. Revised also requires a different top pairing from Prior.
Traded requires that the equalizer die to opposing gunfire as the tie breaks.
Lead measures time until the first advantage on correct calls.</p>
<p>Falls identifies the first losing side’s casualty, using the lower slot in ties.
Scores identifies the shooter for a single opposing gun death.
Fresh uses the latest measurements.
Prior keeps the earlier measurements but knows who tied, the current roster and public clock.
Both predict from the equalizer. The previous top pair appears below.
Jasmine Finish estimates T win. Tracks cover two seconds.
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
    i, p, _ = read(z, "strict", "fresh")
    _, alt, _ = read(z, "strict", "prior")
    prev = previous(z)[i]
    opening = np.flatnonzero(prev != i)
    assert t["even"][i[opening]].all()
    recent, post = contacts(z)
    quiet = (~recent[i]) & (post[i] >= 64)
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
        ("Regain · 52%", 0.52),
        ("Swing · 36%", 0.36),
        ("Late · 19%", 0.19),
        ("Both · 38%", 0.38),
        ("Pair · 30%", 0.30),
        ("Hold · 47%", 0.47),
        ("Traded · 42%", 0.42),
        ("Revised · 30%", 0.30),
    ]
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    lo, hi = np.searchsorted(events[:, 0], [r, r + 1])
    names = [role(k) for k in range(10)]
    cases, answers, rows = [], [], []
    for m, (name, cut) in enumerate(rules):
        eligible = opening
        metrics = ["regain", "swing", "late", "both", "pair", "hold", "traded", "pair"]
        key = metrics[m]
        pair = law[:, :, :, :5].sum((1, 4))
        best = pair.reshape(n, 50).argmax(1)
        dst = best // 5
        src = best % 5 + 5 * (dst < 5)
        mate = np.where((dst != hero) & (src != hero), hero, -1)
        lag = t["lag"][i]
        priorpair = direct[:, :, :, :5].sum((1, 4)).reshape(n, 50)
        before = priorpair.argmax(1)
        if m == 7:
            eligible = opening[best[opening] != before[opening]]
        if m in (4, 7):
            prob = pair[b, dst, best % 5]
            ref = direct[b, :, dst, best % 5].sum((1, 2))
            good = (t["source"][i] == src) & (t["victim"][i] == dst)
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
                prior=float(ref[take].mean()),
                prior_hits=int(
                    (
                        (t["source"][i[take]] == before[take] % 5 + 5 * (before[take] < 25))
                        & (t["victim"][i[take]] == before[take] // 5)
                    ).sum()
                )
                if m in (4, 7)
                else -1,
                gap=int((np.minimum(post[i[s], src[s]], post[i[s], dst[s]]) >= 64).sum()) if m in (4, 7) else -1,
                clean=int((quiet[s, src[s]] & quiet[s, dst[s]] & (lead >= 64)).sum()) if m in (4, 7) else -1,
                former_win=int((d.win.to_numpy()[r[s]] == (hero[s] >= 5)).sum()),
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
            former = "CT" if k < 5 else "T"
            title = f"{former} breaks the tie first"
            call = [
                title + ".",
                f"{label} breaks the tie first.",
                title + " after more than one second.",
                title + " and leads at two and eight seconds.",
                f"{role(a)} kills {role(c)} to break the tie.",
                title + " and leads at two seconds.",
                f"{role(k)} falls to gunfire as {former} retakes the lead.",
                f"{role(a)} kills {role(c)} to break the tie.",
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
            if lag[j] <= 128:
                front = former if correct["regain"][j] else label
                log.append((lag[j], 3, f"{front} breaks the tie"))
            out = [f"+{tick / 64:.3f} s {what}" for tick, _, what in sorted(set(log))]
            if lag[j] > 128:
                out.append("No lead within two seconds")
            else:
                for seconds, bit in [(2, 2), (8, 1)]:
                    result = "ahead" if t["end"][u] & bit else "level or behind"
                    out.append(f"{front} {result} at {seconds} s or round end")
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

            ps = int(before[j] % 5 + 5 * (before[j] < 25))
            pv = int(before[j] // 5)
            elapsed = (at - z["tick"][prev[j]]) / 64
            note = (
                f"Prior on this call {ref[j]:.1%} · Top pair with {elapsed:.2f} s old measurements "
                f"was {role(ps)} killing {role(pv)} ({priorpair[j, before[j]]:.1%})."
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
    table.to_csv(OUT / "unakitedeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "unakite.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
