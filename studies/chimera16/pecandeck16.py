"""Pecan. Offline spectator alerts with a full second before personal activity.

Require no personal discharge, opposing firearm HP or death through
tick 64. Correct outcomes in ticks 65..320. All live players eligible,
one call per list per round. Ties on gun damage count as dealt. Current
information is estimated from the demo, not observed perception.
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
from merantiscore16 import actual
from osierbank16 import FILE as CUES
from pecanbank16 import FILE as PECAN
from rotateroute16 import bootstrap
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Can a teammate trade?", "Before the first shot")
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
<p>◆ marks the selected player. The other ring marks Kauri’s leading possible opponent
for the opening exchange. They need not meet. Each player row gives their chance of firing within
three seconds, dying within five and dying within five after a quiet second. Scrub the last four
samples to see incoming lines. Those are estimates from the spectator view.</p>
<p>Every call requires a quiet first second with no personal gunfire, opposing gun damage dealt
or taken, or death. The call then covers the next four seconds. Ties count as dealing damage first.
The direct list uses a single death probability. The others first forecast whether the opening second
stays quiet. The step list excludes recent incoming sightlines. The shot, trade and T win
forecasts come from Osier. Lead measures time to the called
event on hits. Each list keeps the first call per round. Compare loads a different series.
Offline spectator use only.</p>
"""
        + s[s.index("<script>") :]
    )
    return s.replace(
        "g.half+' hits had over half a second of warning.'",
        "g.activity_two+' hits had at least 2 s before the first personal shot, gun damage or death.'",
    )


def shots(t):
    ev = np.load(OUT / "popfire-local.npz")["events"]
    ev = ev[(ev[:, 2] >= 0) & (ev[:, 4] == 1) & (ev[:, 5] == 2)]
    lo, hi = np.searchsorted(ev[:, 0], [t["g"], t["g"] + 1])
    first_shot = np.full(t["when"].shape, 999)
    for b, (l, h) in enumerate(zip(lo, hi, strict=True)):
        dt = ev[l:h, 1] - t["clock"][b]
        ok = (dt > 0) & (dt <= 320)
        np.minimum.at(first_shot[b], ev[l:h, 2][ok], dt[ok])
    np.testing.assert_array_equal(t["when"], np.where(first_shot <= 192, first_shot, 999))
    return first_shot


def main():
    d = development()[0]
    z = read()
    _, fall, killer, _ = events(d, z)
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(OUT / "kauriscore-local.npz") as f:
        k0 = dict(f)
    np.testing.assert_array_equal(t["r"], k0["r"])
    with np.load(CUES) as f:
        q = dict(f)
    with np.load(MERANTI) as f:
        a0 = dict(f)
    with np.load(OUT / "osierscore-local.npz") as f:
        y = dict(f)

    with np.load(OUT / "pecanscore-local.npz") as f:
        w = dict(f)
    with np.load(PECAN) as f:
        u = dict(f)
    np.testing.assert_array_equal(t["r"], u["r"])
    with np.load(OUT / "oakgrid-local.npz") as f:
        holder = f["carrier"]
    for tab in (a0, y, q, w):
        np.testing.assert_array_equal(tab["r"], t["r"])
    observed_bank = actual(t, a0)
    loc = np.arange(len(t["r"]))

    def counts(v):
        return v.reshape(len(loc), 10, 5, 4).sum(2).astype(int)

    watch = counts(q["track"][..., 4])
    eye = counts(q["track"][:, REV, :, 4])
    steps = t["heard"][:, :, 0].any(2) & ~watch.any(2) & t["live"]

    fire = shots(t)
    first_event = np.minimum(np.minimum(fire, a0["lag"]), np.minimum(q["hit"], u["hit"]).min(2))
    np.testing.assert_array_equal(u["phase"] == 0, first_event > 64)
    scores = [w["clean"], w["direct"], steps * w["clean"], w["contact"], w["taken"], w["held"]]
    cases, answers, rows = [], [], []
    modes = [
        ("Quiet death · 25%", 0.25),
        ("Direct death · 25%", 0.25),
        ("Step, no line · 20%", 0.2),
        ("Gun damage · 40%", 0.4),
        ("Takes first · 25%", 0.25),
        ("Deals and lives · 20%", 0.20),
    ]
    for m, (name, cut) in enumerate(modes):
        victims = scores[m].argmax(1)
        p = scores[m][loc, victims]
        # Kauri indexes target, then opposing source. Pick by either direction.
        pair = k0["exchange"][:, :50]
        row = (pair + pair[:, REV]).reshape(-1, 10, 5)[loc, victims]
        killers = 5 * (1 - victims // 5) + row.argmax(1)
        lived = a0["lag"][loc, victims]

        contact = u["hit"][loc, victims].min(1)
        actual_lag = lived if m < 3 else contact
        clear = u["phase"][loc, victims] == 0
        good = clear & (actual_lag > 64) & (actual_lag < 999)
        if m == 4:
            good &= u["outcome"][loc, victims] % 3 == 2
        if m == 5:
            good &= u["outcome"][loc, victims] == 1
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
                trades=int((t["wait"][hit] < 999).sum()),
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
            if m == 2:
                assert steps[b, v]

            action = [
                "dies",
                "dies",
                "dies",
                "deals or takes gun damage",
                "takes gun damage first",
                "deals damage first and survives",
            ][m]
            call = f"{foe} stays quiet for one second, then {action} in the next four"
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
                f"Joint forecasts for {foe} · Quiet then deals first and lives {w['held'][b, v]:.1%}, "
                f"quiet then takes first and dies {w['lost'][b, v]:.1%}. "
                f"Trade by three seconds {y['trade'][b]:.1%}. T win {y['win'][b]:.1%}."
            )
            story = " → ".join(map(str, watch[b, v]))
            late = w["direct"][b] if m == 1 else w["clean"][b]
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
    table.to_csv(OUT / "pecandeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "pecan.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
