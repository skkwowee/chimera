"""Gentian. Pause after a kill and predict another player's response.
One qualifying call per round per list. Only forecasts at the kill are
visible before reveal. Future frames use a separate spatial scale.
"""

import json

import numpy as np
import pandas as pd
from balsadeck16 import screen
from cedarview16 import first
from dahliadeck16 import page as shell
from dahliagrid16 import OFF, grid
from gentianscore16 import OUT, bootstrap, development, load, read
from salalbank16 import geometry
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Where is the next fight?", "Who lands the first hit?")
    s = s.replace(" involved · ", " contact · ").replace("+' die'", "+' secure'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
Choose a player outside the kill. Contact means their first opposing firearm damage exchange in the
next two seconds. Other players can fight first. A tie between different exchanges counts as a miss.
Gold marks the killer when outside the ringed pair.</p>
<p>Dealt and Taken require the named opponent and direction. Timed also calls a half-second interval.
Late requires a first exchange after a full second with any opponent.
The Secure list requires dealing the first hit, getting a gun kill and surviving to two seconds or round end.
Return requires a gun kill, then death to an opposing gun with the responder still alive on that tick.
For Late, Secure and Return, the opponent ring only selects the camera.
The main forecast uses one distribution over timing, opponent and direction. Clock predicts timing separately.
The roster secure column tracks a gun kill with survival regardless of who hits first.
Estimates freeze at the kill. T win uses the Access model.</p>
<p>Eye is estimated after smoke and flash checks.
Gun and Step are nearby demo events without another friendly source in range in the same bin.
Fired marks own gunfire. The final two history bins each cover 125 ms.
The review connects recorded poses at 125 ms intervals. Paths omit walls and height.
A cross marks the last live sample. Cues cannot establish what a player perceived or why they moved.</p>
"""
        + s[s.index("<script>") :]
    )


def modes(p):
    return [
        p["role"][:, :, 0],
        p["role"][:, :, 1],
        p["events"].reshape(-1, 10, 40),
        p["timing"][:, :, 2:].sum(2, keepdims=True),
        p["joint"][:, :, :8:2, 2].sum(2, keepdims=True),
        p["fate"][:, :, 4:5],
    ]


def main():
    z, y = load()
    d = development()[0]
    i, p = read(z, "strict", "direct")
    table = modes(p)
    base = modes(read(z, "strict", "hazard")[1])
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
        ("Dealt · 75%", 0.75),
        ("Taken · 60%", 0.6),
        ("Timed · 65%", 0.65),
        ("Late · 31%", 0.31),
        ("Secure · 49%", 0.49),
        ("Return · 9%", 0.09),
    ]
    names = [role(k) for k in range(10)]
    cases, answers, rows = [], [], []
    bins = ["0–0.5 s", "0.5–1 s", "1–1.5 s", "1.5–2 s"]
    for m, (name, cut) in enumerate(rules):
        score = table[m]
        src = (score.max(2) * mask).argmax(1)
        pick = score[b, src].argmax(1)
        prob = score[b, src, pick]
        ref = base[m][b, src, pick]
        camera = pick % 5 if m < 3 else p["role"][b, src].sum(1).argmax(1)
        dst = (1 - src // 5) * 5 + camera
        tag = y["tag"][i, src]
        code = y["choice"][i, src]
        fate = y["fate"][i, src]
        safe = fate == 2
        good = [tag == pick, tag == 5 + pick, code == pick, (code >= 20) & (code < 40), safe & (tag < 5), fate == 4][m]
        lag = [y["lag"][i, src]] * 4 + [z["frag"][i, src], z["lost"][i, src]]
        lag = lag[m]
        ids = b[(prob >= cut) & mask.any(1)]
        assert mask[ids, src[ids]].all()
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
                eligible=len(np.unique(r[mask.any(1)])),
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

            verb = "deals damage to" if pick[j] % 10 < 5 else "takes damage from"
            what = [
                f"hits {role(c)} first",
                f"takes the first hit from {role(c)}",
                f"{verb} {role(c)} in {bins[pick[j] // 10]}",
                "has first contact after one second",
                "hits first, gets a kill and survives",
                "gets a kill then falls to return fire",
            ][m]
            call = f"{role(a)} {what}."
            out = []
            if tag[j] < 10:
                enemy = role(5 * (1 - a // 5) + tag[j] % 5)
                text = f"{role(a)} hits {enemy}" if tag[j] < 5 else f"{enemy} hits {role(a)}"
                out.append(f"{text} at +{y['lag'][u, a] / 64:.3f} s")
            else:
                out.append("Tied first hits" if y["lag"][u, a] <= 128 else "No gun damage exchange")
            if z["frag"][u, a] <= 128:
                out.append(f"{role(a)} gets a gun kill at +{z['frag'][u, a] / 64:.3f} s")
            if z["lost"][u, a] <= 128:
                out.append(f"{role(a)} falls at +{z['lost'][u, a] / 64:.3f} s")
            if fate[j] == 4:
                out.append("Return confirmed")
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

            note = f"Clock {ref[j]:.1%} · Camera on {role(a)} and {role(c)}."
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
                    fire=p["dir"][j].sum(1).tolist(),
                    die=p["fate"][j, :, 2].tolist(),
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
    table.to_csv(OUT / "gentiandeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "gentian.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
