"""Bayberry. Offline spectator review one second after impact.
First qualifying forecast per round per mode, with matched comparisons
drawn from other series using observed features only. Future outcomes
are in a separate layer. Lead to the earlier event for two-part calls.
"""

import json

import numpy as np
import pandas as pd
from asterdeck16 import future
from asterdeck16 import page as shell
from balsadeck16 import screen
from bayberryscore16 import OUT, bootstrap, development, first, later, read, update
from scipy.spatial.distance import cdist
from tarndeck16 import role
from xyliascore16 import FILE


def page():
    s = shell().replace("Who can recover the C4?", "Who fights during the recovery?")
    s = s.replace("Pick a player outside the first duel.", "One second after gun damage, C4 is loose.")
    s = s.replace("Focus on the two players", "Focus on rings and release")
    s = (
        s.replace('max="34" value="34" id="post"', 'max="18" value="18" id="post"')
        .replace("el('post').value=34", "el('post').value=18")
        .replace("(f<=32?f/16:2+(f-32)/2)", "(f<=16?f/16:1+(f-16)/2)")
        .replace("c.mode>=6&&f===3", "f===3")
        .replace("'Impact'", "'Update'")
    )
    s = (
        s.replace("AFTER IMPACT", "AFTER UPDATE")
        .replace("after impact", "after update")
        .replace(" fire first · ", " in hit · ")
        .replace("+' fall'", "+' collect'")
    )
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both sides appear, even when out of sight.
The square marks an estimated release location. C4 can move. Forecasts use information through the update.
Stale uses earlier positions and sight with current health and action history.</p>
<p>Collect covers the next four seconds. Late requires at least a second of warning.
In hit means giving or taking the first opposing gun damage within four seconds or through half a second after pickup,
whichever ends first. Different directed pairs sharing the first tick count as no unique hit.
Split names a collector in gold and a different T in the hit. Trio adds the exact CT.
Self requires the collector to be involved. Only Directed specifies who hits whom.
For two events, lead runs to the earlier one. A CT ring is a camera suggestion unless the call names a CT.</p>
<p>Eye estimates a sight line after smoke and flash checks. Step and Gun indicate nearby demo events
without a nearby friendly source in that bin. Fired indicates own gunfire. The earliest frame shows only sight.
The other frames summarize the preceding 125 ms. None establishes what a player noticed or why they moved.
Paths omit walls and height. Reveal shows samples every 62.5 ms for one second, then at 1.5 and 2 s.
A cross marks the last live sample. Later events appear in the text.</p>
"""
        + s[s.index("<script>") :]
    )


def parts(x):
    tab = x["table"]
    q = tab[:, :5, :50].reshape(-1, 5, 5, 5, 2)
    dist = q * (1 - np.eye(5)[None, :, :, None, None])
    both = q.sum((3, 4))
    return [
        tab[:, :5].sum(2),
        x["late"],
        tab[:, :, :50].sum(1),
        dist.sum((3, 4)),
        dist.sum(4),
        np.diagonal(both, axis1=1, axis2=2),
    ]


def exchange(edge):
    a, c = edge // 10, 5 + edge // 2 % 5
    return f"{role(a)} hits {role(c)}" if edge % 2 == 0 else f"{role(c)} hits {role(a)}"


def main():
    d = development()[0]
    t, b, v = update()
    pred = read(t, "strict", "fresh", later)
    alt = parts(read(t, "strict", "stale", later))
    probs = parts(pred)
    with np.load(FILE) as f:
        ids = v["ids"]
        np.testing.assert_array_equal(f["e"][ids], t["e"])
        post = future(dict(e=f["e"]))[ids, :, 16:]
    n = len(ids)
    ix = np.arange(n)
    fight = probs[2].reshape(n, 5, 5, 2)
    involvement = np.c_[fight.sum((2, 3)), fight.sum((1, 3))]
    collect = np.c_[probs[0], np.zeros_like(probs[0])]
    y = v["y"][:, 16]
    k = b["who"]
    when = b["acquire"] - v["age"]
    damage = v["lag"][:, 1]
    mask = v["age"] == 64
    modes = [
        ("Collect · 60%", 0.6),
        ("Late · 40%", 0.4),
        ("Directed · 55%", 0.55),
        ("Split · 20%", 0.2),
        ("Trio · 15%", 0.15),
        ("Self · 20%", 0.2),
    ]
    cases, answers, rows = [], [], []
    names = [role(k) for k in range(10)]
    for m, (name, cut) in enumerate(modes):
        x = probs[m].reshape(n, -1)
        chosen = x.argmax(1)
        p = x[ix, chosen]
        ref = alt[m].reshape(n, -1)[ix, chosen]
        src = chosen.copy()
        ally = np.full(n, -1)
        ct = np.where(t["order"] >= 5, t["live"], False)
        gap = np.linalg.norm(t["pos"][:, :, 3, :3] - b["target"][:, 1, None], axis=-1)
        dst = 5 + np.where(ct, gap, np.inf).argmin(1) % 5
        good = k == chosen
        lag = when
        if m == 1:
            good &= when >= 64
        if m == 2:
            src = chosen // 10
            dst = 5 + chosen // 2 % 5
            good = y == chosen
            lag = damage
        if m >= 3:
            lag = np.minimum(when, damage)
            if m in (3, 4):
                pair = chosen if m == 3 else chosen // 5
                ally = pair // 5
                src = pair % 5
                good = (k == ally) & (y // 10 == src)
                if m == 4:
                    dst = 5 + chosen % 5
                    good &= y // 2 % 5 == dst - 5
            else:
                good &= y // 10 == src
        selected = ix[mask & (p >= cut)]
        take = selected[first(t["r"][selected], t["clock"][selected], p[selected])]
        take = take[np.argsort(-p[take], kind="stable")]
        r = t["r"][take]
        hit = take[good[take]]
        lead = lag[hit]
        print(name, len(hit), len(take))
        assert ((lead > 0) & (lead <= 256)).all() and 0 < len(lead) < len(take)
        stats = bootstrap(d, r)(good[take].astype(float))
        rows.append(
            dict(
                mode=name,
                n=len(take),
                eligible=len(np.unique(t["r"][mask])),
                hits=len(lead),
                false=len(take) - len(lead),
                mean=float(p[take].mean()),
                rate=float(good[take].mean()),
                low=float(stats["low"]),
                high=float(stats["high"]),
                median=float(np.median(lead) / 64),
                half=int((lead > 32).sum()),
                one=int((lead >= 64).sum()),
                t_won=int(d.win.to_numpy()[t["r"][hit]].sum()),
            )
        )
        a0 = t["pos"][take, t["order"][take, src[take]], 3]
        b0 = t["pos"][take, t["order"][take, dst[take]], 3]
        design = np.c_[
            a0[:, 5] / 50,
            b0[:, 5] / 50,
            np.linalg.norm(a0[:, :3] - b0[:, :3], axis=1) / 700,
            t["live"][take[:, None], t["order"][take]].reshape(-1, 2, 5).sum(2),
            t["j"][take] // 5,
            a0[:, 7] / 4000,
            b0[:, 7] / 4000,
        ]
        cost = cdist(design, design)
        series = d.series.to_numpy()[r]
        cost[series[:, None] == series] = np.inf
        neighbor = cost.argmin(1)
        assert (series != series[neighbor]).all()
        near = neighbor + len(cases)
        printed = set()
        for u, other in zip(take, near, strict=True):
            entry = d.iloc[t["r"][u]]

            a, c, j, third = map(int, (src[u], dst[u], t["j"][u], ally[u]))
            order = t["order"][u]
            live = t["live"][u, order]
            assert live[a] and live[c] and (third < 0 or (live[third] and third != a))
            close = [a, c, third] if third >= 0 else [a, c]
            layers = [k for k in range(10) if live[k] and k not in close] + close
            pose = t["pos"][u, order, :4]
            tags = np.zeros((10, 4, 4), int)
            tags[:, :, 0] = pose[:, :, 5]
            eye = t["geom"][u, :4, :, :, 3]
            opp = np.arange(10)[:, None] // 5 != np.arange(10) // 5
            tags[:, :, 1] = (eye * opp).any(2).T[order]
            tags[:, 1:, 2:] = t["signal"][u, order, 1:4, 4:][:, :, ::-1]
            actions = np.where(t["signal"][u, order, :4, 0], "Fired", "—")
            actions[:, 0] = "—"

            call = [
                f"{role(a)} collects in four seconds.",
                f"{role(a)} collects in one to four seconds.",
                f"{exchange(chosen[u]) if m == 2 else ''} first.",
                f"{role(max(third, 0))} collects and {role(a)} is in the first hit.",
                f"{role(max(third, 0))} collects and the first hit is between {role(a)} and {role(c)}.",
                f"{role(a)} collects and is in the first hit.",
            ][m]
            out = []
            if k[u] < 5:
                result = "survives" if b["safe"][u] else "falls within 2 s"
                out.append(f"{role(k[u])} collects at +{when[u] / 64:.2f}s and {result}")
            else:
                out.append("No pickup within four seconds")
            if y[u] < 50:
                out.append(f"{exchange(y[u])} at +{damage[u] / 64:.3f}s")
            else:
                out.append("No unique first hit in the window")
            out.append("T won the round" if entry.win else "CT won the round")
            observed = post[u].copy()
            end = np.where(observed[:, :, 5] > 0, np.arange(19), -1).max(1)
            assert np.array_equal(end >= 0, live)
            for f in range(1, 19):
                lost = observed[:, f, 5] <= 0
                observed[lost, f] = observed[lost, f - 1]
            answers.append(
                dict(
                    ok=bool(good[u]),
                    text=" · ".join(out),
                    end=end.tolist(),
                    wide=screen(observed, np.flatnonzero(live)),
                    close=screen(observed, close),
                )
            )

            seconds = t["context"][u, 1] * 90
            note = f"Stale {ref[u]:.1%} · C4 released {b['record'][u, 1]:.2f}s ago."
            value = f"Any pickup {collect[u].sum():.1%} · Any unique hit {probs[2][u].sum():.1%}."
            point = np.zeros_like(pose[:1])
            point[0, :, :3] = b["target"][u, 1]
            pose = np.concatenate([pose, point], axis=0)
            wide = np.flatnonzero(live).tolist() + [10]
            close = close + [10]
            orig = role(t["i"][u])
            cases.append(
                dict(
                    mode=m,
                    near=int(other),
                    match=" vs ".join(entry.pair.upper().split("|")),
                    meta=f"{entry['map'].title()} · Round {entry['round']} · {seconds:.2f}s after freeze",
                    p=float(p[u]),
                    hit=f"1 s since {orig} hit {role(j)}",
                    call=call,
                    t=role(a),
                    ct=role(c),
                    names=names,
                    src=a,
                    dst=c,
                    ally=third,
                    action=actions.tolist(),
                    fire=involvement[u].tolist(),
                    die=collect[u].tolist(),
                    order=layers,
                    wide=screen(pose, wide),
                    close=screen(pose, close),
                    tags=tags.tolist(),
                    value=value,
                    live=live.tolist(),
                    note=note,
                )
            )
            if good[u] not in printed:
                printed.add(good[u])
                print(
                    m,
                    u,
                    cases[-1]["match"],
                    cases[-1]["meta"],
                    cases[-1]["hit"],
                    call,
                    p[u],
                    note,
                    value,
                    answers[-1]["text"],
                )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "bayberrydeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "bayberry.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
