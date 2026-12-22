"""Elderberry. Pause after a kill and predict another player's response.
One qualifying call per round per list. Only forecasts at the kill are
visible before reveal. Future frames use a separate spatial scale.
"""

import json

import numpy as np
import pandas as pd
from balsadeck16 import screen
from dahliadeck16 import page as shell
from dahliagrid16 import OFF, grid
from elderberryscore16 import OUT, bootstrap, development, first, load, read
from salalbank16 import geometry
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Where is the next fight?", "Who changes direction?")
    s = s.replace(" involved · ", " turn · ").replace("+' die'", "+' secure'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
Call a live player other than the killer. One ring marks that player and one marks an opponent for the camera.
Only Line requires that opponent. A third gold ring marks the original killer when outside the pair.</p>
<p>At half a second, a turn means at least 15 degrees from the original yaw.
The largest forward or sideways component must reach 35 units for a move in that direction.
Set requires a smaller displacement on both axes and no turn.
Line predicts the estimated visible opponent closest to the player’s aim at half a second.
Secure requires a live pose at half a second, then a gun kill and survival through two seconds or round end.
Turn and secure requires both. All estimates are frozen at the kill until reveal.</p>
<p>World uses map axes without relative bearings. Eye is estimated after smoke and flash checks.
Gun and Step are nearby demo events without another friendly source in range in the same bin.
Fired marks own gunfire. The final two history bins each cover 125 ms.
The review connects recorded poses at 125 ms intervals. Paths omit walls and height.
A cross marks the last live sample. Cues cannot establish what a player perceived or why they moved.</p>
"""
        + s[s.index("<script>") :]
    )


def modes(p):
    joint = p["joint"]
    return [
        p["turn"][:, :, 1:],
        p["move"][:, :, 3:],
        p["move"][:, :, 2:3],
        p["act"][:, :, 0, 0, None],
        p["aim"][:, :, :5],
        p["state"][:, :, 1:2],
        joint[:, :, 1:, :, 1].sum((2, 3))[:, :, None],
    ]


def main():
    z, y = load()
    d = development()[0]
    i, p = read(z, "strict", "relative")
    table = modes(p)
    base = modes(read(z, "strict", "world")[1])
    with np.load(OUT / "elderberryupdate-strict-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        change, keep = f["active"], f["keep"]
    # Keep a valid estimate even if the round ends before the update.
    with np.load(OUT / "dahliavalue-strict-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        win = f["access"]
        assert np.isfinite(win[i]).all()
    x = grid(z)
    g = geometry(z["frame"], x[:, :4], np.arange(len(x)), z["seconds"][:, None] + OFF[:4] / 64)
    n = len(i)
    hero = z["i"][i]
    r = z["r"][i]
    b = np.arange(n)
    mask = z["live"][i] & (hero[:, None] != np.arange(10))
    rules = [
        ("Turn · 40%", 0.4),
        ("Strafe · 75%", 0.75),
        ("Back · 55%", 0.55),
        ("Set · 90%", 0.9),
        ("Line · 35%", 0.35),
        ("Secure · 25%", 0.25),
        ("Turn and secure · 11%", 0.11),
    ]
    cases, answers, rows = [], [], []
    names = [role(k) for k in range(10)]
    turn = ["held yaw", "turned left", "turned right"]
    move = ["stayed within threshold", "moved forward", "moved back", "strafed left", "strafed right"]
    for m, (name, cut) in enumerate(rules):
        score = table[m]
        src = (score.max(2) * mask).argmax(1)
        pick = score[b, src].argmax(1)
        prob = score[b, src, pick]
        ref = base[m][b, src, pick]
        camera = pick if m == 4 else p["aim"][b, src, :5].argmax(1)
        dst = (1 - src // 5) * 5 + camera
        ac = y["action"][i, src]
        poseok = ac < 15
        safe = y["state"][i, src] == 1
        good = [
            ac // 5 == 1 + pick,
            ac % 5 == 3 + pick,
            ac % 5 == 2,
            ac == 0,
            y["aim"][i, src] == pick,
            safe,
            safe & (ac >= 5),
        ][m] & poseok
        lag = y["kill"][i, src] if m == 5 else np.full(n, 32)
        ids = b[prob >= cut]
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
                eligible=len(np.unique(r)),
                hits=len(s),
                false=len(take) - len(s),
                mean=prob[take].mean(),
                rate=good[take].mean(),
                low=float(stat["low"]),
                high=float(stat["high"]),
                median=float(np.median(lead) / 64),
                one=int((lead >= 64).sum()),
                secure=int(safe[s].sum()),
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

            side = "left" if pick[j] == 0 else "right"
            what = [
                f"turns {side}",
                f"strafes {side}",
                "moves back",
                "stays set",
                f"has {role(c)} closest to aim in estimated view",
                "gets a gun kill and survives",
                "turns, then gets a gun kill and survives",
            ][m]
            call = f"{role(a)} {what}."
            out = []
            if poseok[j]:
                out.append(f"At +.50 s {role(a)} {turn[ac[j] // 5]} and {move[ac[j] % 5]}")
                opp0 = y["aim"][u, a]
                out.append(f"Closest in view {role(opp0 + 5 * (1 - a // 5))}" if opp0 < 5 else "No estimated sight")
                if y["kill"][u, a] <= 128:
                    out.append(f"Gun kill at +{y['kill'][u, a] / 64:.2f}s")
                if y["death"][u, a] <= 128:
                    out.append(f"Falls at +{y['death'][u, a] / 64:.2f}s")
            else:
                out.append("No live sample at half a second")
            if keep[u]:
                out.append(f"T win estimate at +.50 s {change[u]:.1%}")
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

            note = f"World {ref[j]:.1%} · Camera on {role(a)} and {role(c)}."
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
                    fire=p["turn"][j, :, 1:].sum(1).tolist(),
                    die=p["state"][j, :, 1].tolist(),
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
    table.to_csv(OUT / "elderberrydeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "elderberry.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
