"""Lavender. Who starts under pressure and does the hold last?
Freeze the kill. Only the reveal uses subsequent events or round length.
One first qualifying call per round and mode on development games.
"""

import json

import numpy as np
import pandas as pd
from balsadeck16 import screen
from cedarview16 import first
from dahliadeck16 import page as shell
from dahliagrid16 import OFF, grid
from fuseclock16 import rounds
from heatherscore16 import OUT, bootstrap, development, load
from lavenderscore16 import data, read
from salalbank16 import geometry
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Where is the next fight?", "Will a T still be alive at the defuse?")
    s = s.replace(" involved · ", " fire · ").replace("+' die'", "+' start'")
    s = s.replace('max="16" value="16" id="post"', 'max="40" value="40" id="post"')
    s = s.replace("el('post').value=16", "el('post').value=40")
    s = s.replace("(f/8).toFixed(3)+' s'", "p.sec[f].toFixed(3)+' s · '+p.touch[f]")
    s = s.replace("let lines=[];", "let lines=[];svg+=point(coord);")
    s = s.replace("let svg='',active=[];", "let svg=point(src),active=[];")
    s = s.replace(
        "function draw()",
        """function point(data){
      const [x,y]=data[10][0];
      return '<rect x="'+(x-6)+'" y="'+(y-6)+'" width="12" height="12" stroke="white" fill="#de704a"/>';
    }
    function draw()""",
    )
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
Orange square marks the planter position. Rings mark the nominated CT and the live T closest to the bomb.
A gold ring marks the killer if different. Freeze at the kill. Compare Condition with Parallel.</p>
<p>Start names the next CT seen defusing. Contested requires a T alive at that start.
Short means the CT stops defusing within a second, including by death. It says nothing about intent.
Short under and Finish under require a contested start. Finish requires success on that same hold.
These are joint chances from the kill. Lead is to the start.</p>
<p>The roster shows gunfire probability within two seconds and probability of starting first.
Eye estimates sight with smoke and flash checks. Gun and Step are nearby demo reports without
a nearby friendly source in the bin. Fired indicates own fire. Bins are 125 ms. Kit is recorded at the kill.
T win uses Jasmine Finish. No cue proves perception or intent.</p>
<p>Reveal checks full ticks for attempts. The timeline samples 41 frames through round end.
Short taps can fall between samples. Crosses mark last live samples. Paths omit walls and height.</p>
"""
        + s[s.index("<script>") :]
    )


def field(pose, slots, bomb):
    marker = np.zeros_like(pose[:1])
    marker[:, :, :3] = bomb
    return screen(np.concatenate([pose, marker]), [*slots, 10])


def scores(q):
    p = q["p"]
    return [
        p.sum((2, 3, 4)),
        p[:, :, :, 1].sum((2, 3)),
        p[..., [1, 3]].sum((2, 3, 4)),
        p[:, :, :, 1][..., [1, 3]].sum((2, 3)),
        p[:, :, :, 1, 0].sum(2),
    ]


def main():
    kdata = data()
    ids, q = read(kdata, "strict", "condition")
    _, ref = read(kdata, "strict", "parallel")
    selected = np.flatnonzero(kdata["active"][ids])
    h = ids[selected]
    i = kdata["idx"][h]
    z, _ = load()
    d = development()[0]
    r = z["r"][i]
    np.testing.assert_array_equal(r, kdata["r"][h])
    with np.load(OUT / "jasminevalue-strict-local.npz") as f:
        win = np.full(len(z["r"]), np.nan)
        win[f["idx"]] = f["finish"]
        assert np.isfinite(win[i]).all()
    records = {key: (start, pos, e) for key, start, _, pos, e in rounds(d) if key in set(r)}
    x = grid(z)
    g = geometry(z["frame"], x[:, :4], np.arange(len(x)), z["seconds"][:, None] + OFF[:4] / 64)
    b = np.arange(len(i))
    mask = z["live"][i]
    hero = z["i"][i]
    who = kdata["who"][h]
    rules = [
        ("Start · 50%", 0.5),
        ("Contested · 30%", 0.3),
        ("Short · 15%", 0.15),
        ("Short under · 13%", 0.13),
        ("Finish under · 13%", 0.13),
    ]
    names = [role(k) for k in range(10)]
    cases, answers, rows = [], [], []
    for m, (name, cut) in enumerate(rules):
        score = scores(q)[m][selected]
        dst = score.argmax(1) + 5
        src = np.where(mask[:, :5], kdata["route"][h, :5], np.inf).argmin(1)
        lag = kdata["lag"][h]
        finish = kdata["finish"][h]
        ctwin = kdata["win"][h] == 0
        yes = who == dst
        under = kdata["contested"][h]
        quick = kdata["hold"][h] <= 64
        good = [yes, yes & under, yes & quick, yes & quick & under, yes & finish & under][m]
        prob = score[b, dst - 5]
        base = scores(ref)[m][selected, dst - 5]
        keep = np.flatnonzero(prob >= cut)
        take = keep[first(r[keep], z["tick"][i[keep]], prob[keep])]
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
                low=stat["low"],
                high=stat["high"],
                median=float(np.median(lead) / 64),
                one=int((lead >= 64).sum()),
                parallel=base[take].mean(),
                none=int((who[take] == 10).sum()),
                wrong=int(((who[take] != 10) & ~yes[take]).sum()),
                ct_win=int(ctwin[s].sum()),
            )
        )
        a0 = x[i[take], 3, src[take]]
        b0 = x[i[take], 3, dst[take]]
        design = np.c_[
            a0[:, 5] / 50,
            b0[:, 5] / 50,
            np.linalg.norm(a0[:, :3] - b0[:, :3], axis=1) / 700,
            z["live"][i[take]].reshape(-1, 2, 5).sum(2),
            kdata["age"][h[take]] / 640,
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

            item = h[j]
            bomb = kdata["bomb"][item]
            start, poses, ev = records[r[j]]
            now = z["tick"][u] - start
            call = (
                role(c)
                + [
                    " starts first.",
                    " starts first with a T alive.",
                    " starts first and stops within a second.",
                    " starts first with a T alive and stops within a second.",
                    " starts first with a T alive and finishes.",
                ][m]
            )
            times = np.rint(np.linspace(now, len(poses) - 1, 41)).astype(int)
            post = poses[times].copy()
            observed = post[:, :, [2, 3, 4, 5]].transpose(1, 0, 2)
            end = np.where(post[:, :, 0].T > 0, np.arange(41), -1).max(1)
            assert np.array_equal(end >= 0, live)
            for f in range(1, 41):
                lost = post[f, :, 0] <= 0
                observed[lost, f] = observed[lost, f - 1]
            touch = [
                " ".join(role(person) for person in np.flatnonzero((row[:, 1] > 0) & (row[:, 0] > 0))) or "No hold"
                for row in post
            ]
            if who[j] < 10:
                on = now + lag[j]
                off = on + kdata["hold"][item]
                ct = who[j]
                t_live = poses[on, :5, 0] > 0
                assert t_live.any() == under[j]
                result = "finished" if finish[j] else "failed"
                if not finish[j] and off < len(poses):
                    result = "ended alive" if poses[off, ct, 0] > 0 else "ended dead"
                shooters = ev[on : on + 64, :5, 4].any(0) & t_live
                out = [
                    f"{role(who[j])} started at +{lag[j] / 64:.3f} s",
                    f"{t_live.sum()} T alive at start · {shooters.sum()} fired in the next second",
                    f"First hold {kdata['hold'][item] / 64:.3f} s · {result}",
                ]
            else:
                out = ["No observed attempt"]
            final = kdata["wonby"][item]
            if final < 10:
                out.append(f"{role(final)} defused")
            out.append("T won the round" if entry.win else "CT won the round")
            answers.append(
                dict(
                    ok=bool(good[j]),
                    text=" · ".join(out),
                    end=end.tolist(),
                    sec=((times - now) / 64).tolist(),
                    touch=touch,
                    wide=field(observed, np.flatnonzero(live), bomb),
                    close=field(observed, close, bomb),
                )
            )
            note = f"Parallel {base[j]:.1%} · {role(c)} " + ("has a kit." if kdata["kit"][item, c] else "has no kit.")
            value = f"Plant +{now / 64:.2f} s · T win {win[u]:.1%}"
            roster = np.r_[np.zeros(5), scores(q)[0][selected[j]]]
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
                    fire=q["act"][selected[j], :, 2].tolist(),
                    die=roster.tolist(),
                    order=layers,
                    wide=field(pose, np.flatnonzero(live), bomb),
                    close=field(pose, close, bomb),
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
    table.to_csv(OUT / "lavenderdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "lavender.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
