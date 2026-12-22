"""Camellia. Which player joins a fight after at least one second?

Spectator only. First qualifying call per round per mode. Always select
a player outside the starting injury. Both directions count for personal
contact. Outcomes, tracks and one-second win forecast appear only upon
reveal. Use the survival-weighted Redirect adjustment as an exploratory
replay forecast. Compare with Chain at the exact same player and pair.
"""

import json

import numpy as np
import pandas as pd
from asterdeck16 import future
from balsadeck16 import screen
from camelliascore16 import OUT, bootstrap, development, first, load, modify, outside, read
from scipy.spatial.distance import cdist
from tarndeck16 import role
from zinniadeck16 import page as shell


def page():
    s = shell().replace("Who follows up on the kill?", "Who joins the fight a second later?")
    s = s.replace("the next two seconds of movement", "three seconds of movement")
    s = s.replace(" fire first · ", " delayed · ").replace("+' fall'", "+' secure'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review of both teams, including hidden players.
A delayed exchange is a player’s first opposing gun damage given or taken from one to three seconds after impact.
Any earlier damage involving that player or a tie between different directed pairs at the first tick misses.
Entry names only the player. Rival adds the opponent. Strike adds who lands the first hit.
Other lists require the named pair.
Secure and Lost require a kill in the indicated direction and survival of the killer through three seconds.
Trade requires either player to kill the other, then die
to a surviving opponent within two seconds and by the three-second deadline.
Both live requires both to survive through the deadline. Convert adds the first hit to Secure.</p>
<p>Per-player forecasts stay fixed as you scrub the history. Secure on a player card sums over all opponents.
Chain shows the forecast before shifting probability away from opponents at risk from other players.
Revealing shows a fresh win estimate at one second if the round is open.
Changes reflect all new observations and a different model.
Neither estimate proves what caused a win.</p>
<p>Eye estimates a sight line after smoke and flash checks.
Step and Gun indicate nearby demo events without a nearby friendly source in that bin.
Fired marks own gunfire. The first frame shows only sight.
Later bins cover 125 ms. Cues cannot establish perception or intent.
Tracks omit walls and height. Recorded samples run every 62.5 ms for two seconds and then at 2.5 and 3 s.
A cross marks the last live sample.</p>
"""
        + s[s.index("<script>") :]
    )


def modes(q):
    x = q.reshape(-1, 10, 2, 5, 6)
    return [
        x.sum((2, 4)),
        x.sum((2, 4)),
        q.sum(3),
        x[..., 0].sum(2),
        x[..., 1].sum(2),
        x[..., 2:4].sum((2, 4)),
        x[..., 4].sum(2),
        x[:, :, 1, :, 0],
    ]


def main():
    d = development()[0]
    t, bank, y = load()
    base = read(t, "strict", "chain")
    data = modes(modify(t, "strict", base, "redirect"))
    ctrl = modes(base["late"])
    post = future(t)
    with np.load(OUT / "camelliavalue-strict-local.npz") as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        np.testing.assert_array_equal(f["clock"], t["clock"] + 64)
        win, update, opened = f["impact"], f["path"], f["open"]
    n = len(t["r"])
    b = np.arange(n)
    mask = outside(t)
    lists = [
        ("Entry · 50%", 0.50),
        ("Rival · 40%", 0.40),
        ("Strike · 22%", 0.22),
        ("Secure · 16%", 0.16),
        ("Lost · 14%", 0.14),
        ("Trade · 4%", 0.04),
        ("Both live · 7.5%", 0.075),
        ("Convert · 14%", 0.14),
    ]
    cases, answers, rows = [], [], []
    names = [role(k) for k in range(10)]
    for m, (name, cut) in enumerate(lists):
        q = data[m]
        scores = q.sum(2) if m == 0 else q.max(2)
        source = (scores * mask).argmax(1)
        p = scores[b, source]
        pick = q[b, source].argmax(1)
        target = (1 - source // 5) * 5 + pick % 5
        ref = ctrl[m][b, source]
        ref = ref.sum(1) if m == 0 else ref[b, pick]
        lag = y["dt"][b, source]
        good = y["late"][b, source].copy()
        if m:
            good &= target == y["opp"][b, source]
        fate = y["fate"][b, source]
        if m == 2:
            good &= pick == y["actor"][b, source]
        if m in (3, 4, 6):
            good &= fate == {3: 0, 4: 1, 6: 4}[m]
        if m == 5:
            good &= np.isin(fate, [2, 3])
        if m == 7:
            good &= (fate == 0) & (y["actor"][b, source] >= 5)
        ids = b[p >= cut]
        take = ids[first(t["r"][ids], t["clock"][ids], p[ids])]
        take = take[np.argsort(-p[take], kind="stable")]
        r = t["r"][take]
        hit = take[good[take]]
        lead = lag[hit]
        assert ((lead >= 64) & (lead <= 192)).all() and len(lead)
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
                two=int((lead >= 128).sum()),
                one=int((lead >= 64).sum()),
                round_won=int((t["won"][hit] == (source[hit] < 5)).sum()),
                trades=int(np.isin(fate[hit], [2, 3]).sum()),
                early=int((lag[take] < 64).sum()),
                absent=int((lag[take] > 192).sum()),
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
            cross = np.arange(10)[:, None] // 5 != np.arange(10) // 5
            tags[:, :, 1] = (eye * cross).any(2).T[order]
            tags[:, 1:, 2:] = t["signal"][u, order, 1:4, 4:][:, :, ::-1]
            actions = np.where(t["signal"][u, order, :4, 0], "Fired", "—")
            actions[:, 0] = "—"

            third = -1
            srcname, dstname = role(a), role(v)
            giver, receiver = (srcname, dstname) if pick[u] >= 5 else (dstname, srcname)
            call = [
                f"{srcname} gives or takes a first hit at 1–3 s. Possible opponent {dstname}.",
                f"{srcname} first exchanges damage with {dstname} at 1–3 s.",
                f"First exchange for {srcname} at 1–3 s. {giver} hits {receiver}.",
                f"Delayed exchange. {srcname} kills {dstname} and survives.",
                f"Delayed exchange. {dstname} kills {srcname} and survives.",
                f"Delayed exchange. One of {srcname} and {dstname} kills the other and is traded.",
                f"Delayed exchange for {srcname} with {dstname}. Both survive.",
                f"Delayed exchange. {srcname} hits {dstname} first, kills them and survives.",
            ][m]
            out = []
            watched = source[u]
            if y["valid"][u, watched]:
                rival = role(order[y["opp"][u, watched]])
                who, whom = (srcname, rival) if y["actor"][u, watched] >= 5 else (rival, srcname)
                out.append(f"{who} hits {whom} at +{lag[u] / 64:.3f}s")
                out.append(
                    [
                        srcname + " kills and survives",
                        rival + " kills and survives",
                        srcname + " kills and is traded",
                        rival + " kills and is traded",
                        "Both survive",
                        "Other ending",
                    ][fate[u]]
                )
            elif lag[u] <= 192:
                out.append("Tied first damage")
            else:
                out.append(f"No gun damage involving {srcname}")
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
            end = np.where(observed[:, :, 5] > 0, np.arange(35), -1).max(1)
            assert np.array_equal(end >= 0, live)
            for f in range(1, 35):
                lost = observed[:, f, 5] <= 0
                observed[lost, f] = observed[lost, f - 1]

            side = "T" if j < 5 else "CT"
            if opened[u]:
                out.insert(-1, f"At +1 s, {side} win estimate {update[u]:.1%}")
            answers.append(
                dict(
                    ok=bool(good[u]),
                    text=" · ".join(out),
                    end=end.tolist(),
                    wide=screen(observed, np.flatnonzero(live)),
                    close=screen(observed, [a, v, third] if third >= 0 else [a, v]),
                )
            )

            seconds = t["context"][u, 1] * 90
            value = f"{side} win at impact {win[u]:.1%}."
            note = f"Chain {ref[u]:.1%} · {srcname} first exchange at 1–3 s {data[0][u, watched].sum():.1%}."
            wide = np.flatnonzero(live).tolist()
            close = [a, v]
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
                    ally=third,
                    action=actions.tolist(),
                    fire=data[0][u, order].sum(-1).tolist(),
                    die=data[3][u, order].sum(-1).tolist(),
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
    table.to_csv(OUT / "camelliadeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "camellia.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
