"""Yarrowbay. Spectator-only replay at injury, with outcomes hidden.

Show four frames through the pause. On reveal, draw a second view
using only live poses in the next two seconds. Neither that view's
scale nor positions influence pre-reveal content. Each list keeps
one qualifying call per round. Lead to contact on sight lists, lead
to outgoing hit on Damage and to the kill on Secure.
"""

import json

import numpy as np
import pandas as pd
from balsadeck16 import screen
from cedarview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap
from scipy.spatial.distance import cdist
from tarndeck16 import role
from willowfinscore16 import late, outside
from xyliadeck16 import page as shell
from xylianet16 import START, K
from xyliareact16 import cue
from xyliascore16 import BANK, FILE, read
from yarrowbaygrid16 import GRID
from yarrowbayscore16 import LABEL
from yarrowbayscore16 import read as react


def page():
    s = shell().replace("Who comes into view next?", "Who lands the first hit?")
    s = s.replace("recorded quarter-second samples", "recorded 62.5 ms samples").replace(
        'max="8" value="8" id="post"', 'max="32" value="32" id="post"'
    )
    s = s.replace("el('post').value=8", "el('post').value=32").replace("(f/4).toFixed(2)", "(f/16).toFixed(3)")
    s = (
        s[: s.index("Fire requires a")]
        + """Damage requires the player to deal gun damage to that new opponent before taking
gun damage from them, or on the same tick. The window runs from the sample
through 31 ticks later. Secure requires killing that opponent and surviving
through three seconds. Only Named and Late line require the ringed opponent. A
player can fire at someone else. Damage before the first sampled line appears
separately.</p>
"""
        + s[s.index("<p>Eye is estimated") :]
    )
    return s.replace(
        "Win combines current conditions and predicted two-second losses.",
        "Win blends a direct model with predicted losses and objective states. "
        "Plant and end without a plant refer to the next 15 seconds.",
    )


def future(t):
    with np.load(GRID) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        return f["x"].transpose(0, 2, 1, 3)


def main():
    d = development()[0]
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(BANK) as f:
        bank = dict(f)
    with np.load(START) as f:
        ray = f["ray"]
    q = read(t, "strict", "both")
    line = read(t, "strict", "solo")
    q2 = react(t, "strict", "chain")
    s2 = react(t, "strict", "solo")
    with np.load(LABEL) as f:
        y = dict(f)
    post = future(t)
    with np.load(OUT / "yarrowbayvalue-strict-local.npz") as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        win, plant, stop = f["branch"], f["plant"], f["end"]
    n = len(t["r"])
    b = np.arange(n)
    away = outside(t)
    modes = [
        ("Entry · 45%", 0.45),
        ("Named · 20%", 0.20),
        ("New line · 55%", 0.55),
        ("Late line · 25%", 0.25),
        ("Damage · 20%", 0.20),
        ("Secure · 20%", 0.20),
    ]
    cases, answers, rows = [], [], []
    names = [role(k) for k in range(10)]
    for m, (name, cut) in enumerate(modes):
        mask = away.copy()
        x = late(q["gun"])[..., :10]
        z = late(line["gun"])[..., :10]
        scores = x.sum(2)
        ref = z.sum(2)
        other = x.argmax(2)
        if m == 1:
            scores = x.max(2)
            ref = np.take_along_axis(z, other[..., None], 2).squeeze(-1)
        if m >= 2:
            mask &= cue(t).reshape(n, 10, 5).any(2)
            other = q2["named"].argmax(2)
            if m == 2:
                scores = q2["named"].sum(2)
                ref = s2["named"].sum(2)
            elif m == 3:
                other = q2["delayed"].argmax(2)
                scores = q2["delayed"].max(2)
                ref = np.take_along_axis(s2["delayed"], other[..., None], 2).squeeze(-1)
            else:
                key, j = ("pair", 0) if m == 4 else ("finish", 1)
                scores = q2[key][:, :, j]
                ref = s2[key][:, :, j]
        source = (scores * mask).argmax(1)
        p = scores[b, source] * mask[b, source]
        which = other[b, source]
        pick = 5 * source + which % 5
        target = K[pick]
        lag = bank["lag"][b, source]
        tag = bank["role"][b, source]
        good = (lag >= 64) & (tag < 10)
        if m == 1:
            good &= tag == which
        if m >= 2:
            lag = y["dt"][b, source]
            good = lag <= 128
            if m == 3:
                good &= (lag >= 64) & (y["opp"][b, source] == which)
            if m == 4:
                good = y["pair"][b, source] == 0
                lag = lag + y["give"][b, source]
            if m == 5:
                good = y["fate"][b, source] == 1
                opp = (1 - source // 5) * 5 + np.minimum(4, y["opp"][b, source])
                lag = t["dt"][b, opp]
        ids = b[p >= cut]
        take = ids[first(t["r"][ids], t["clock"][ids], p[ids])]
        take = take[np.argsort(-p[take], kind="stable")]
        r = t["r"][take]
        hit = take[good[take]]
        lead = lag[hit]
        assert ((lead > 0) & (lead <= 192)).all() and len(lead)
        stats = bootstrap(d, r)(good[take].astype(float))
        rows.append(
            dict(
                mode=name,
                n=len(take),
                eligible=len(np.unique(t["r"][mask.any(1)])),
                hits=len(lead),
                false=len(take) - len(lead),
                mean=float(p[take].mean()),
                rate=float(good[take].mean()),
                low=float(stats["low"]),
                high=float(stats["high"]),
                median=float(np.median(lead) / 64),
                half=int((lead > 32).sum()),
                one=int((lead >= 64).sum()),
                round_won=int(t["won"][hit].sum()),
                trades=int((t["outcome"][hit] == 3).sum()),
            )
        )
        src = t["pos"][take, source[take], 3]
        dst = t["pos"][take, target[take], 3]
        design = np.c_[
            src[:, 5] / 50,
            dst[:, 5] / 50,
            np.linalg.norm(src[:, :3] - dst[:, :3], axis=1) / 700,
            t["alive"][take, :, 0].reshape(-1, 2, 5).sum(2),
            t["j"][take] // 5,
            src[:, 7] / 4000,
            dst[:, 7] / 4000,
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
            a, v, j = int(t["order"][u, source[u]]), int(t["order"][u, target[u]]), int(t["j"][u])
            order = t["order"][u]
            live = t["alive"][u, order, 0]
            assert live[a] and live[v]
            layers = [k for k in range(10) if live[k] and k not in (a, v)] + [a, v]
            pose = t["pos"][u, order, :4]
            tags = np.zeros((10, 4, 4), int)
            tags[:, :, 0] = pose[:, :, 5]
            eye = t["geom"][u, :4, :, :, 3]
            mask = np.arange(10)[:, None] // 5 != np.arange(10) // 5
            tags[:, :, 1] = (eye * mask).any(2).T[order]
            tags[:, 1:, 2:] = t["signal"][u, order, 1:4, 4:][:, :, ::-1]
            actions = np.where(t["signal"][u, order, :4, 0], "Fired", "—")
            actions[:, 0] = "—"
            call = f"Watch {role(a)} for their first gun kill or death in 1–3 s. Possible opponent {role(v)}."
            if m == 1:
                winner, loser = (a, v) if which[u] >= 5 else (v, a)
                call = f"First lethal exchange for {role(a)} in 1–3 s. {role(winner)} kills {role(loser)}."
            if m == 2:
                call = f"A new line involving {role(a)} within 2 s. Watch {role(v)} as a possibility."
            if m == 3:
                call = f"The first new line for {role(a)} involves {role(v)} at 1–2 s."
            if m == 4:
                call = f"{role(a)} hits first or ties on the new line. Watch {role(v)}."
            if m == 5:
                call = f"{role(a)} kills the new opponent and survives 3 s. Possible opponent {role(v)}."
            out = []
            watched = source[u]
            if y["opp"][u, watched] < 5:
                rival = order[5 * (1 - watched // 5) + y["opp"][u, watched]]
                when = y["dt"][u, watched] / 64
                eye0 = [role(a) + " only", role(rival) + " only", "both"][y["status"][u, watched]]
                out.append(f"{role(a)} and {role(rival)} at +{when:.3f}s, possible sight for {eye0}")
                if y["before"][u, watched].any():
                    out.append("Gun damage between these players already occurred after impact and before this sample")
                give, take0 = (y[key][u, watched] for key in ("give", "take"))
                if min(give, take0) > 31:
                    out.append("No gun damage between this pair in the next half second")
                else:
                    who = "Both hit" if take0 == give else role(a if give < take0 else rival) + " hits first"
                    out.append(f"{who} in this pair at +{when + min(give, take0) / 64:.3f}s")
                event = y["turn"][u, watched]
                if event == 2:
                    out.append(f"No immediate shot or gun injury for {role(a)}")
                else:
                    kind, what = [("fire", "fires"), ("hurt", "takes gun damage")][event]
                    out.append(f"{role(a)} {what} at +{when + y[kind][u, watched] / 64:.2f}s")
            else:
                out.append(f"No new sight line for {role(a)}")
            for k in np.argsort(t["dt"][u]):
                tick = t["dt"][u, k]
                if not 0 < tick <= 192:
                    continue
                msg = f"{role(order[k])} falls at +{tick / 64:.2f}s"
                by = bank["gun"][u, 5 * k : 5 * k + 5]
                if by.min() == tick:
                    msg += f" to {role(order[(1 - k // 5) * 5 + by.argmin()])}"
                out.append(msg)
            if not out:
                out.append("No deaths in three seconds")
            out.append("T won the round" if entry.win else "CT won the round")
            observed = post[u].copy()
            end = np.where(observed[:, :, 5] > 0, np.arange(33), -1).max(1)
            assert np.array_equal(end >= 0, live)
            for f in range(1, 33):
                lost = observed[:, f, 5] <= 0
                observed[lost, f] = observed[lost, f - 1]
            answers.append(
                dict(
                    ok=bool(good[u]),
                    text=" · ".join(out),
                    end=end.tolist(),
                    wide=screen(observed, np.flatnonzero(live)),
                    close=screen(observed, [a, v]),
                )
            )
            side = "T" if j < 5 else "CT"
            net = q["death"][u, 5:].sum() - q["death"][u, :5].sum()
            value = (
                f"{side} expected 2 s balance {net:+.2f} · {side} win {win[u]:.1%} "
                f"· Plant {plant[u]:.1%} · End unplanted {stop[u]:.1%}."
            )
            seconds = t["context"][u, 1] * 90
            counts = " → ".join(map(str, np.rint(9 * ray[u, pick[u], :, 0]).astype(int)))
            note = f"{role(a)} to {role(v)} · Open points {counts}. Solo {ref[u, source[u]]:.1%}."
            orig = role(t["i"][u])
            cases.append(
                dict(
                    mode=m,
                    near=int(other),
                    match=" vs ".join(entry.pair.upper().split("|")),
                    meta=f"{entry['map'].title()} · Round {entry['round']} · {seconds:.2f}s after freeze",
                    p=float(p[u]),
                    hit=f"{orig} hit {role(j)} · {int(pose[j, -1, 5])} HP left",
                    call=call,
                    t=role(min(a, v)),
                    ct=role(max(a, v)),
                    names=names,
                    src=a,
                    dst=v,
                    action=actions.tolist(),
                    fire=q["turn"][u, order, 0].tolist(),
                    die=q["death"][u, order].tolist(),
                    order=layers,
                    wide=screen(pose, np.flatnonzero(live)),
                    close=screen(pose, [a, v]),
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
    table.to_csv(OUT / "yarrowbaydeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "yarrowbay.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
