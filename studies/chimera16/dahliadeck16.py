"""Dahlia. Spectator review at the kill with a hidden quarter-second update.

Each list retains one qualifying call per round. Late forecasts require
at least one second of warning. Camera and closest comparison use only
through-kill observations. End states, later positions and any updated
estimates stay hidden until reveal. Real team order across all tracks.
"""

import json

import numpy as np
import pandas as pd
from balsadeck16 import screen
from dahliagrid16 import OFF, grid
from dahliascore16 import OUT, K, V, bootstrap, development, first, later, load, read
from salalbank16 import geometry
from scipy.spatial.distance import cdist
from tarndeck16 import role
from zinniadeck16 import page as shell


def page():
    s = shell().replace("Who follows up on the kill?", "Where is the next fight?")
    s = s.replace("Pick a player outside the first duel.", "Start at a gun kill.")
    s = s.replace('max="34" value="34" id="post"', 'max="16" value="16" id="post"')
    s = s.replace("el('post').value=34", "el('post').value=16").replace("(f<=32?f/16:2+(f-32)/2)", "(f/8)")
    s = s.replace(" fire first · ", " involved · ").replace("+' fall'", "+' die'")
    s = s.replace("AFTER IMPACT", "AFTER KILL").replace("'Impact'", "'Kill'").replace("after impact", "after kill")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams and unseen opponents appear.
Rings show the called pair. An additional gold ring marks the original killer if outside that pair.
Next calls the first opposing gun kill anywhere in two seconds, including direction.
Elsewhere requires that neither member be the original killer.
Damage calls the first opposing firearm HP damage anywhere.
Trade and Repeat follow the original killer’s next opposing gun kill or death,
even if others fight first. Late lists require the first qualifying event at 1–2 s.
Ties across different directed pairs miss.</p>
<p>Involved covers either role in the next gun kill anywhere. Die is any death within two seconds.
Parallel forecasts damage and the kill independently. The round estimate uses Access.
Reveal includes an updated next-kill forecast at +.25 s if the round remains open without a death,
with the original deadline. A forecast change cannot show why a round was won.</p>
<p>Tracks show players alive immediately after the kill. Eye estimates sight after smoke and flash checks.
Gun and Step are nearby events without another nearby friendly source in that bin.
Fired marks own gunfire. Events cover the last two 125 ms bins. Earlier frames show only sight.
These proxies cannot establish hearing, attention or team intent. Tracks omit walls and height.
A cross marks the last live sample. Later samples are spaced .125 s apart.</p>
"""
        + s[s.index("<script>") :]
    )


def fields(p):
    g = p["kill"][:, :100].reshape(-1, 2, 50)
    h = p["hp"][:, :100].reshape(-1, 2, 50)
    u = p["personal"][:, :100].reshape(-1, 2, 50)
    return [g.sum(1), g.sum(1), g[:, 1], h.sum(1), u.sum(1), u.sum(1), u[:, 1]]


def main():
    z = load()
    d = development()[0]
    i, p = read(z, "strict", "chain")
    _, baseline = read(z, "strict", "parallel")
    table = fields(p)
    base = fields(baseline)
    with np.load(OUT / "dahliavalue-strict-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        win = f["access"]
    updates = {}
    with np.load(later("strict", "fresh")) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"][f["idx"]])
        nextlaw = f["pred"][:, 101:201].reshape(-1, 2, 50).sum(1)
        for u, val in zip(f["idx"], nextlaw, strict=True):
            k = val.argmax()
            updates[u] = f"At +.25 s, leading next kill {role(V[k])} over {role(K[k])} at {val[k]:.1%}"
    x = grid(z)
    g = geometry(z["frame"], x[:, :4], np.arange(len(x)), z["seconds"][:, None] + OFF[:4] / 64)
    np.testing.assert_allclose(g[:, [1, 3]], z["geom"], atol=1e-5)
    codes = z["marks"]

    def describe(u, k, what):
        code = codes[u, k]
        if code >= 100:
            return f"No unique {what}"
        a = code % 50
        return f"{what} at +{z['lag'][u, k] / 64:.3f}s, {role(V[a])} over {role(K[a])}"

    n = len(i)
    h = z["i"][i]
    r = z["r"][i]
    b = np.arange(n)
    involvement = table[0] @ ((V[:, None] == np.arange(10)) | (K[:, None] == np.arange(10)))
    modes = [
        ("Next · 70%", 0.70),
        ("Elsewhere · 50%", 0.5),
        ("Late next · 18%", 0.18),
        ("Damage · 75%", 0.75),
        ("Trade · 60%", 0.60),
        ("Repeat · 35%", 0.35),
        ("Late reply · 18%", 0.18),
    ]
    cases, answers, rows = [], [], []
    names = [role(k) for k in range(10)]
    for m, (name, cut) in enumerate(modes):
        score = table[m].copy()
        if m == 1:
            score[(h[:, None] == V) | (h[:, None] == K)] = 0
        if m == 4:
            score[h[:, None] != K] = 0
        if m == 5:
            score[h[:, None] != V] = 0
        choice = score.argmax(1)
        prob = score[b, choice]
        ref = base[m][b, choice]
        which = 0 if m == 3 else 2 if m >= 4 else 1
        true = codes[i, which]
        lag = z["lag"][i, which]
        good = (true < 100) & (true % 50 == choice)
        if m in (2, 6):
            good &= lag >= 64
        ids = b[prob >= cut]
        take = ids[first(r[ids], z["tick"][i[ids]], prob[ids])]
        take = take[np.argsort(-prob[take], kind="stable")]
        s = take[good[take]]
        lead = lag[s]
        assert 0 < len(s) < len(take) and (lead > 0).all()
        stat = bootstrap(d, r[take])(good[take].astype(float))
        rows.append(
            dict(
                mode=name,
                n=len(take),
                eligible=len(np.unique(r)),
                hits=len(s),
                false=len(take) - len(s),
                mean=prob[take].mean(),
                rate=good[take].mean(),
                low=float(stat["low"]),
                high=float(stat["high"]),
                median=float(np.median(lead) / 64),
                one=int((lead >= 64).sum()),
                planted=int(z["plant"][i[take]].sum()),
            )
        )
        a0 = x[i[take], 3, V[choice[take]]]
        b0 = x[i[take], 3, K[choice[take]]]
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
            a, c, k = map(int, (V[choice[j]], K[choice[j]], h[j]))
            third = k if k not in (a, c) else -1
            live = z["live"][u]
            assert live[a] and live[c] and live[k]
            close = list(dict.fromkeys([a, c, k]))
            layers = [slot for slot in range(10) if live[slot] and slot not in close] + close
            pose = x[u, :4].transpose(1, 0, 2)
            tags = np.zeros((10, 4, 4), int)
            tags[:, :, 0] = pose[:, :, 5]
            opp = np.arange(10)[:, None] // 5 != np.arange(10) // 5
            tags[:, :, 1] = (g[u, :, :, :, 3] * opp).any(2).T
            tags[:, 2:, 2:] = z["packets"][u, :, :, 4:][:, :, ::-1]
            actions = np.full((10, 4), "—", dtype="U5")
            actions[:, 2:] = np.where(z["packets"][u, :, :, 0], "Fired", "—")
            event = [
                "Next kill",
                "Next kill outside the original killer",
                "Next kill at 1–2 s",
                "Next damage",
                "Trade",
                "Repeat",
                "Killer’s next exchange at 1–2 s",
            ][m]
            call = f"{event} · {role(a)} {'hits' if m == 3 else 'kills'} {role(c)}."
            out = [describe(u, 0, "Damage"), describe(u, 1, "Next kill"), describe(u, 2, "Killer’s follow-up")]
            if u in updates:
                out.insert(0, updates[u])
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
            note = f"Parallel {ref[j]:.1%} · Any unique next kill {table[0][j].sum():.1%}."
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
                    fire=involvement[j].tolist(),
                    die=p["units"][j, :, 2].tolist(),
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
    table.to_csv(OUT / "dahliadeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "dahlia.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
