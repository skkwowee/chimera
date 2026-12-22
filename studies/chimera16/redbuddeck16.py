"""Redbud. First call per round at fixed thresholds. Spectator development only.

Select a player, opponent and possibly damage direction from held
probabilities. Require a full quiet second for the marked player and
a first opposing firearm exchange for them by five. Ties count as
outgoing, then lower slot. Trade is a gun kill
between the pair then a teammate's gun kill of the killer within two
seconds, by five, with that teammate surviving the tick.
"""

import json

import numpy as np
import pandas as pd
from balsadeck16 import screen
from cedarview16 import events, first
from estuarygrid16 import read
from history16 import OUT, development
from irokobank16 import BANK
from irokodeck16 import page as shell
from kauribank16 import REV
from merantibank16 import FILE as MERANTI
from merantiscore16 import actual as observed
from osierbank16 import FILE as CUES
from pecanbank16 import FILE as PECAN
from quincebank16 import FILE
from redbudnet16 import path
from redbudscore16 import enrich
from rotateroute16 import bootstrap
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Can a teammate trade?", "Who survives the exchange?")
    s = s.replace(
        "Watch the most likely duel. Who else could take the next shot before the three seconds run out?",
        "Choose a player. Follow the sightlines into the pause, then check how much warning they had.",
    )
    s = s.replace("FORECAST · WITHIN 3 S", "FORECAST AT PAUSE").replace("Reveal the next 3 s", "Reveal the outcome")
    s = s.replace("c.names[j]+' · '+unit", "c.names[j]+(c.holder===j?' · C4':'')+' · '+unit")
    s = s.replace("' shot<br><small>'", "' shot · '+pct(c.die[j])+' death<br><small>'")
    s = s.replace(
        "pct(c.die[j])+' death<br><small>'",
        """pct(c.die[j])+' death<br><small>'+pct(c.late[j])+' quiet loss · '+
        (f>0?c.watch[j][f-1]+' lines in · ':'')""",
    )
    s = s.replace("Rings mark the forecast pair", "Rings show the player and a possible opponent")
    s = s.replace("c.names[j]+(c.holder", "(c.dst===j?'◆ ':'')+c.names[j]+(c.holder")
    s = (
        s[: s.index("<p>Every list takes")]
        + """

<p>◆ marks the player. The second ring marks the predicted opponent. For the first second
the marked player must neither fire, exchange gun damage with opponents nor die. A teammate
can already be in a fight. Watch the first opposing gun damage for the marked player
in the next four seconds. Simultaneous hits count as dealing first, then the lower opponent slot.</p>
<p>Both trade lists call the pair and a trade in either direction. Parallel uses a single ending
forecast after a possible exchange. Sequence separately predicts the first death and response.
The next two lists call the first damage direction and which of the two survives through five
seconds. The step list also requires a recent estimated step cue at the pause.
Lead measures time to the opening damage, not to the trade.</p>
<p>Each list keeps one first call per round. Compare loads a different series.
Player rows show three-second firing risk from Osier and five-second death risk including
the chance of death after a quiet second. T win comes from Osier. The trade estimate covers
any possible first exchange for the marked player, followed by one killing the other
and a teammate killing the killer within two seconds, all by five. Spectator use only.</p>
"""
        + s[s.index("<script>") :]
    )
    return s.replace(
        "g.half+' hits had over half a second of warning.'",
        "g.activity_two+' hits gave at least two seconds before personal activity.'",
    )


def main():
    d = development()[0]
    z = read()
    _, fall, killer, _ = events(d, z)
    with np.load(BANK) as f:
        t = dict(f)

    with np.load(FILE) as f:
        data = dict(f)

    def load(key):
        with np.load(path("strict", key)) as f:
            np.testing.assert_array_equal(f["r"], t["r"])
            return f["pred"].astype(float)

    v = load("full")
    p0 = v
    a1 = enrich(v, t["live"], 68)
    a2 = enrich(p0, t["live"], 128)
    a1["quiet"] = v[..., 0]
    a2["quiet"] = p0[..., 0]
    with np.load(CUES) as f:
        q = dict(f)
    with np.load(MERANTI) as f:
        a0 = dict(f)
    with np.load(OUT / "osierscore-local.npz") as f:
        y = dict(f)

    with np.load(PECAN) as f:
        u = dict(f)
    np.testing.assert_array_equal(t["r"], u["r"])
    with np.load(OUT / "oakgrid-local.npz") as f:
        holder = f["carrier"]
    for tab in (a0, y, q, data):
        np.testing.assert_array_equal(tab["r"], t["r"])
    observed_bank = observed(t, a0)
    loc = np.arange(len(t["r"]))

    def counts(v):
        return v.reshape(len(loc), 10, 5, 4).sum(2).astype(int)

    watch = counts(q["track"][..., 4])
    eye = counts(q["track"][:, REV, :, 4])
    steps = t["heard"][:, :, 0].any(2) & ~watch.any(2) & t["live"]

    fire = data["shot"]
    first_event = np.minimum(np.minimum(fire, a0["lag"]), np.minimum(q["hit"], u["hit"]).min(2))
    np.testing.assert_array_equal(u["phase"] == 0, first_event > 64)
    row = a1["joint"].reshape(len(loc), 10, 2, 5, 6)
    ref = a2["joint"].reshape(row.shape)
    scores = [
        row[..., 4:].sum((2, 4)),
        ref[..., 4:].sum((2, 4)),
        row[:, :, 0, :, 2],
        row[:, :, 1, :, 1],
        steps[..., None] * row[:, :, 0, :, 2],
        a1["opponent"][..., :5],
    ]
    cases, answers, rows = [], [], []
    modes = [
        ("Sequence trade · 4%", 0.04),
        ("Parallel trade · 4%", 0.04),
        ("Hits and survives · 20%", 0.20),
        ("Takes and falls · 20%", 0.2),
        ("Step then survives · 15%", 0.15),
        ("Either direction · 40%", 0.40),
    ]
    for m, (name, cut) in enumerate(modes):
        w = a2 if m == 1 else a1
        victims = scores[m].max(2).argmax(1)
        chosen = scores[m][loc, victims].argmax(1)
        p = scores[m][loc, victims, chosen]
        killers = 5 * (1 - victims // 5) + chosen % 5
        actual_lag = data["delay"][loc, victims]
        clear = data["phase"][loc, victims] == 0
        actual = data["contact"][loc, victims]
        good = (actual < 10) & (actual % 5 == chosen)
        end = data["end"][loc, victims]
        if m < 2:
            good &= end >= 4
        if m in (2, 4):
            good &= (actual < 5) & (end == 2)
        if m == 3:
            good &= (actual >= 5) & (end == 1)
        ids = loc[p >= cut]
        take = ids[first(t["g"][ids], t["clock"][ids], p[ids])]
        take = take[np.argsort(-p[take], kind="stable")]
        r = t["r"][take]
        hit = take[good[take]]
        lag = actual_lag[hit]
        assert ((lag > 64) & (lag < 999)).all()
        stats = bootstrap(d, r)(good[take].astype(float))
        rows.append(
            dict(
                mode=name,
                n=len(take),
                eligible=len(np.unique(t["g"])),
                hits=len(lag),
                false=len(take) - len(lag),
                mean=float(p[take].mean()),
                rate=float(good[take].mean()),
                low=float(stats["low"]),
                high=float(stats["high"]),
                median=float(np.median(lag) / 64),
                half=int((lag > 32).sum()),
                one=int((lag >= 64).sum()),
                early=int((~clear[take]).sum()),
                two=int((lag >= 128).sum()),
                activity=float(np.median(first_event[hit, victims[hit]]) / 64),
                activity_two=int((first_event[hit, victims[hit]] >= 128).sum()),
                round_won=int(((victims[hit] < 5) == t["won"][hit]).sum()),
                trades=int((end[hit] >= 4).sum()),
            )
        )
        src = z["x"][take, -1, killers[take]]
        dst = z["x"][take, -1, victims[take]]
        design = np.c_[
            src[:, 5] / 50,
            dst[:, 5] / 50,
            np.linalg.norm(src[:, :3] - dst[:, :3], axis=1) / 700,
            t["live"][take].reshape(-1, 2, 5).sum(2),
            victims[take] // 5,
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
        for b, other in zip(take, near, strict=True):
            s = t["g"][b]
            entry = d.iloc[t["r"][b]]
            a, v = int(killers[b]), int(victims[b])
            foe = role(v)
            live = t["live"][b]
            assert live[a] and live[v]
            order = [k for k in range(10) if live[k] and k not in (a, v)] + [a, v]
            pose = z["x"][b, [0, 1, 3, 4, 5]].transpose(1, 0, 2)
            tags = np.zeros((10, 5, 4), int)
            tags[:, :, 0] = pose[:, :, 5]
            tags[:, 1:, 1] = eye[b] > 0
            tags[:, -1, 2:] = t["heard"][b, :, ::-1].any(2)

            if m == 4:
                assert steps[b, v]
            peer = role(a)
            if m < 2:
                claim = f"{foe} and {peer} exchange damage and one kills the other before being traded"
            elif m in (2, 4):
                claim = f"{foe} hits {peer} first and only {foe} survives the pair"
            elif m == 3:
                claim = f"{peer} hits {foe} first and only {peer} survives the pair"
            else:
                claim = f"{foe} and {peer} exchange damage in either direction"
            call = f"{foe} stays quiet for a second. Then {claim}."
            lag0 = a0["lag"][b]
            out = []
            shot = fire[b, v]
            if shot < 999:
                out.append(f"{foe} fires at +{shot / 64:.2f}s")
            else:
                out.append(f"{foe} does not fire within five seconds")

            deal, hurt = np.minimum(q["hit"][b, v], u["hit"][b, v])
            if min(deal, hurt) < 999:
                side = "deals and takes" if deal == hurt else ("deals" if deal < hurt else "takes")
                out.append(f"{foe} {side} gun damage at +{min(deal, hurt) / 64:.2f}s")
            else:
                out.append("No personal gun damage through five seconds")

            j = data["contact"][b, v]
            if j < 10:
                actual_foe = 5 * (1 - v // 5) + j % 5
                out.append(f"First opponent {role(actual_foe)}")
                if data["answer"][b, v]:
                    out.append(f"Return damage at +{data['reply'][b, v] / 64:.2f}s")
                else:
                    out.append("No qualifying return hit")
                if data["end"][b, v] >= 4:
                    out.append("The killer was traded")
            for slot in np.argsort(lag0, kind="stable"):
                if lag0[slot] == 999:
                    continue
                idx = killer[s, slot]
                assert fall[s, slot] == lag0[slot] + t["clock"][b]
                text = f"{role(slot)} falls"
                if idx >= 0 and idx != slot:
                    text += f" to {role(idx)}"
                out.append(f"+{lag0[slot] / 64:.2f}s {text}")
            if lag0.min() == 999:
                out.append("No casualty within five seconds")
            if t["wait"][b] != 999:
                out.append(
                    "Trader alive at three seconds" if observed_bank["safe"][b] else "Trader dies by three seconds"
                )
            dead = (lag0 < 999).reshape(2, 5).sum(1)
            out.append(f"Five-second losses T {dead[0]}, CT {dead[1]}")
            out.append("T won the round" if entry.win else "CT won the round")
            answers.append(dict(ok=bool(good[b]), text=" · ".join(out)))

            value = (
                f"Across opponents · Return damage {w['reply'][b, v]:.1%}, paired trade {w['trade'][b, v]:.1%}. "
                f"T win {y['win'][b]:.1%}."
            )
            story = " → ".join(map(str, watch[b, v]))
            late = w["clean"][b]
            die = w["death"][b]
            seconds = (t["clock"][b] - z["start"][b]) / 64
            cases.append(
                dict(
                    mode=m,
                    near=int(other),
                    match=" vs ".join(entry.pair.upper().split("|")),
                    meta=f"{entry['map'].title()} · Round {entry['round']} · {seconds:.2f}s after freeze",
                    p=float(p[b]),
                    hit=f"{foe} · Incoming sightlines {story}",
                    call=call,
                    holder=int(holder[b].argmax()) if holder[b].any() else -1,
                    die=die.tolist(),
                    late=late.tolist(),
                    watch=watch[b].tolist(),
                    t=role(min(a, v)),
                    ct=role(max(a, v)),
                    names=[role(k) for k in range(10)],
                    src=a,
                    dst=v,
                    order=order,
                    wide=screen(pose, np.flatnonzero(live)),
                    close=screen(pose, [a, v]),
                    tags=tags.tolist(),
                    fire=y["slot_fire"][b].tolist(),
                    value=value,
                    live=live.tolist(),
                    note=f"{foe} · Quiet opening second {w['quiet'][b, v]:.1%}, "
                    f"quiet then dead by five seconds {late[v]:.1%}.",
                )
            )
            if good[b] not in printed:
                printed.add(good[b])
                print(m, b, cases[-1]["match"], cases[-1]["meta"], call, p[b], value, answers[-1]["text"])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "redbuddeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "redbud.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
