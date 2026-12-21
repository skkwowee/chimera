"""Development-only race to first response at regular 8-tick landmarks.

Wakeview episodes. For each fresh firearm injury to living j, every
other living teammate i silent for 32 ticks through impact receives
forecasts at impact and 8-tick intervals up to +64. Stop at personal gun
discharge, opposing gun damage received, death or round end. Verify no
outgoing opposing gun HP before a forecast. Exclude all-zero pose frames
only through that forecast. The same player, contact or round may recur.
No future survival or engagement filter. Public roster and shared friendly
telemetry assumed. Enemy identities and unseen enemy locations never
enter predictors. Sampled possible screen presence uses nominal FOV,
scope, map rays, smoke ellipsoids and a conservative positive flash-field
mask. Cleared means the flash field goes to zero over eight ticks. Neither
blindness nor actual perception is established. Wakeview supplies anonymous
steps and gun reports. No message counts as no pulse. Unmatched 125 ms
bins can have several emitters. No assumption of intent or common target.

Horizon is 128 ticks after each forecast, or round end. First is a gun
discharge by i before receiving opposing gun HP or dying. Caught is gun
damage before firing, including no shot. Instant, Soon and Slow partition
First at +1..8, +9..32 and +33..128. Late requires +65..128. Counter means
dealing gun HP to the initial attacker before i is hit or dies, regardless
of victim survival. Delayed adds no personal firearm event in +1..32.
Now is Counter in +1..8. Support requires First strictly before j dies.
Cover and Reply divide Counter before or after j dies, excluding ties.
Safe is First without gun damage received or death. Win uses i's side.

All fits exclude both test teams, map and tournament. Body uses state,
gear and static positions. Glance adds possible current presence. Change
adds personal presence eight ticks earlier. Recovery adds flash changes.
Motion adds observer movement, Prior uses the previous eight ticks and
Other uses a cyclically substituted living teammate with self fallback.
Fire adds victim and other teammates' recent discharges, Lag shifts back
eight ticks. Totals adds coarse anonymous cues, Sound adds own latest bin,
Old lags it, Swap substitutes a teammate's. Rhythm includes braking and
aim interactions. Current removes previous screen presence and its
interactions. Stale uses 16 ticks earlier. Other_open exchanges only the
earlier flag. Duration adds the length of the observed run of presence.
Held requires successive positive samples, not continuous tracking or
even the same enemy. Positive gain favors the model over the reference.
Series bootstrap intervals are pointwise and hold forecasts fixed.

Clock uses one class for no First and 16 exclusive 8-tick bins. All
comparisons keep Rhythm's two-second First probability fixed. Each model
redistributes this mass proportionally to its clipped bin scores, with
uniform fallback at zero. Pooled uses only training bin frequencies.
Clock_first takes the first potentially visible forecast per round.
Clock_call chooses the most probable bin after skipping 0, 1 or 4 bins
without renormalization. Instant and Soon columns there count choices of
bins 0 and 1. First calls take the first threshold crossing per round,
highest score then lowest i, j, episode and age. Lead gives median seconds
on success. Calibration is observed minus predicted. Win rows compare
retrospective subgroups to friendly-only pre-action forecasts.

Matched compares newly present versus held, greedily pairing different
rounds without replacement within series, side, landmark, ally alive and
equipment readiness. Use Euclidean caliper 1.2 on scaled position gap,
health, current movement, cues and friendly fire features. First matches
the earliest potentially visible clock per round. Clean requires ready
and no positive prior flash field. Raw is rate difference, fitted rows
subtract predicted difference. Exploratory with residual confounding.

Local rows index Valeview by k and Refugegrid by e. Clock and tick are
absolute forecast and injury ticks. Event delays start at injury, absent
999. Full means through injury +192, full_window through forecast +128.
Unprefixed direct scores use Rhythm. Tick_p is the normalized clock
forecast plus None. Individual direct forecasts need not sum to one."""

import numpy as np
import pandas as pd
from bayview16 import fit
from history16 import OUT, development
from perception16 import frame
from recoverfield16 import rays
from refugegrid16 import read
from rotateroute16 import bootstrap
from valeview16 import assemble
from wakeview16 import take

AGES = np.arange(0, 65, 8)


def screens(d, z, ep, signals):
    path = OUT / "yarnview-screen-local.npz"
    ages = np.arange(-8, 65, 8)
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(f["ages"], ages)
            np.testing.assert_array_equal(f["ep"], ep)
            return f["on"], f["possible"]
    a, ix = np.where(ages[:, None] < z["remaining"][ep])
    e = ep[ix]
    pose = z["x"][e, z["off"].searchsorted(ages[a])]
    meta = d.iloc[z["r"][e]].reset_index(drop=True)
    clock = (z["tick"][e] + ages[a] - z["start"][e]) / 64
    wall, smoke = rays(meta, pose, clock)
    wide = frame(pose, pose[:, :, 10] > 0)[1]
    side = np.arange(10) // 5
    direct = wide & wall & ~smoke & (side[:, None] != side)
    possible = np.zeros((len(ages), len(ep), 10), bool)
    possible[a, ix] = direct.any(-1)
    on = possible.copy()
    on[a, ix] &= pose[:, :, 14] <= 0
    np.testing.assert_array_equal(on[ages.searchsorted(signals["ages"])], signals["shown"])
    np.savez_compressed(path, ages=ages, ep=ep, on=on, possible=possible)
    return on, possible


def records():
    d = development()[0]
    z = read()
    t, u, (x, spec) = assemble()
    ep, index = np.unique(t["e"], return_inverse=True)
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        np.testing.assert_array_equal(ep, f["ep"])
        signals = dict(f)
    on, possible = screens(d, z, ep, signals)
    np.testing.assert_array_equal(t["seen"], on[1, index, t["i"]])
    return d, z, t, u, x, spec, index, signals, on, possible


def arrays(d, z, base, out, initial, spec, ep, signals, on, possible):
    # Extra older control at impact. Missing past frames rejected below.
    path = OUT / "yarnview-prior-local.npz"
    episodes = signals["ep"]
    if path.exists():
        with np.load(path) as past:
            np.testing.assert_array_equal(episodes, past["ep"])
            start = past["start"]
    else:
        pose = z["x"][episodes, z["off"].searchsorted(-16)]
        meta = d.iloc[z["r"][episodes]].reset_index(drop=True)
        clock = (z["tick"][episodes] - 16 - z["start"][episodes]) / 64
        wall, smoke = rays(meta, pose, clock)
        role = np.arange(10) // 5
        wide = frame(pose, pose[:, :, 10] > 0)[1]
        start = (wall & ~smoke & wide & (role[:, None] != role)).any(-1) & (pose[:, :, 14] <= 0)
        np.savez_compressed(path, start=start, ep=episodes)
    blocks = []
    labels = []
    tables = []

    def append_landmark(n, age):
        # Landmark eligibility only. No use of later observation length.
        e = base["e"]
        missing = (np.abs(z["x"][:, z["off"] <= age]).sum((2, 3)) == 0).any(1)
        live = (z["remaining"][e] > age) & ~missing[e]
        k = np.flatnonzero(live & base["quiet"] & (np.minimum.reduce([out["fire"], out["death"], out["lag"]]) > age))
        t = {name: base[name][k] for name in ("r", "e", "tick", "i", "j", "nearest", "gap")}
        t.update(k=k, age=np.full(len(k), age), clock=t["tick"] + age)
        u = {name: v[k] for name, v in out.items()}
        u["full_window"] = z["remaining"][e] >= age + 128
        assert (u["outgoing"] > age).all()
        row = np.arange(len(k))
        e = t["e"]
        i, j = t["i"], t["j"]
        group = ep[k]
        offsets = np.array([age, age - 8, age - 16])
        indices = np.searchsorted(z["off"], offsets)
        np.testing.assert_array_equal(z["off"][indices], offsets)
        now, prev, older = (z["x"][e, b] for b in indices)
        side = i[:, None] // 5 == np.arange(10) // 5
        active = now[:, :, 5] > 0
        same = side & active
        peers = same & (np.arange(10) != j[:, None])
        assert peers[row, i].all()
        order = (i[:, None] + np.arange(1, 6)) % 5 + 5 * (i[:, None] // 5)
        alt = order[row, peers[row[:, None], order].argmax(1)]
        injured = now[row, j]
        ally_live = injured[:, 5] > 0
        np.testing.assert_array_equal(ally_live, u["ally_dead"] > age)
        shot = signals["shots"][group]
        pulse = signals["sound"][group]
        visible = on[n + 1, group]
        seen = visible[row, i]
        last = on[n, group, i]
        opened = seen & ~last
        state = now[row, i]
        kit = (state[:, 8] > 0) & (state[:, 9] == 0)
        flash = state[:, 14] > 0
        oldflash = prev[row, i, 14] > 0
        cleared = oldflash & ~flash
        nearest = t["nearest"]
        close = np.exp(-t["gap"] / 500)
        parent = z["x"][e, 5, j]
        q = n + 3
        recent = shot[:, :, q]
        others = side & (np.arange(10) != j[:, None]) & (np.arange(10) != i[:, None])
        peer_shots = (others * recent).sum(1)
        ally_shots = recent[row, j]
        assert not recent[row, i].any()
        t.update(
            ally_live=ally_live,
            ready=kit,
            flash=flash,
            cleared=cleared,
            seen=seen,
            prev_seen=last,
            opened=opened,
            steps=pulse[row, i, 0, q],
            loud=pulse[row, i, 1, q],
            ally_shots=ally_shots,
            peer_shots=peer_shots,
            ally_hp=injured[:, 5],
            health=state[:, 5],
            multi=alt != i,
            ally_seen=visible[row, j],
            step32=pulse[row, i, 0, q - 3 : q + 1].sum(1),
            loud32=pulse[row, i, 1, q - 3 : q + 1].sum(1),
        )

        def norm(v):
            return np.linalg.norm(v, axis=-1)

        def angles(p, r):
            yaw = np.deg2rad(p[:, 3] - r[:, 3])
            return np.cos(yaw)

        def forward(p):
            yaw = np.deg2rad(p[:, 3])
            return np.c_[np.cos(yaw), np.sin(yaw)]

        def dot(a, b):
            return (a * b).sum(1)

        def pose(p):
            aim = forward(p)
            rel = parent[:, :2] - p[:, :2]
            delta = rel + 600 * forward(parent)
            gap = norm(rel)
            return np.c_[
                np.exp(-gap / 500),
                dot(aim, rel) / gap.clip(min=1),
                angles(parent, p),
                dot(aim, delta) / norm(delta).clip(min=1),
                norm(delta) / 1500,
            ]

        pos = pose(state)

        def movement(a, b, h):
            first = a[row, h]
            second = b[row, h]
            v = second[:, :2] - first[:, :2]
            speed = norm(v) / 32
            yaw = np.rad2deg(np.arccos(angles(first, second).clip(-1, 1)))
            approach = (pose(second) - pose(first))[:, 1:4]
            relative = parent[:, :2] - first[:, :2]
            toward = dot(relative, v) / norm(relative).clip(min=1) / 32
            return np.c_[
                speed,
                speed < 0.15,
                speed > 0.7,
                yaw.clip(max=60) / 60,
                yaw < 3,
                yaw > 15,
                toward,
                approach,
                dot(v, forward(first)) / 32,
                abs(second[:, 4] - first[:, 4]).clip(max=45) / 45,
            ]

        actual = movement(prev, now, i)
        prior = movement(older, prev, i)
        other = movement(prev, now, alt)
        t.update(speed=actual[:, 0], turn=actual[:, 3] * 60, stopped=(actual[:, 0] < 0.15) & (prior[:, 0] > 0.5))

        def contrast(f):
            return np.c_[f, f[:, [0, 1, 3, 4, 6, 8]] * seen[:, None]]

        def help_fire(b):
            count = shot[:, :, b]
            victim = count[row, j]
            team = (count * others).sum(1)
            return np.c_[
                victim > 0,
                team > 0,
                victim.clip(max=3),
                team.clip(max=3),
                close * (victim > 0),
                close * (team > 0),
                seen * (victim > 0),
                seen * (team > 0),
                ally_live * (team > 0),
            ]

        def heard(h, b):
            a = pulse[row, h, 0, b]
            loud = pulse[row, h, 1, b]
            return np.c_[a, loud, a * loud, a * seen, loud * seen, a * close, loud * close]

        w = age / 64
        body = np.c_[
            np.full(len(k), w),
            np.full(len(k), w * w),
            np.full(len(k), age == 0),
            np.full(len(k), age <= 8),
            i < 5,
            (t["tick"] - z["start"][e]) / 6400,
            nearest,
            t["gap"] / 1000,
            close,
            close**2,
            same.sum(1),
            (active & ~side).sum(1),
            ally_live,
            injured[:, 5:8] / [100, 100, 5000],
            state[:, 5:8] / [100, 100, 5000],
            state[:, 8].clip(0, 30) / 30,
            state[:, 9:12],
            kit,
            flash,
            pos,
            pos * close[:, None],
            close * kit,
            close * ally_live,
            injured[:, 5] < parent[:, 5],
            base["steps"][k],
            base["noise"][k],
            base["ally_steps"][k],
            base["ally_shots"][k].clip(max=4),
        ]
        glance = np.c_[
            seen, seen * kit, seen * ally_live, seen * close, visible[row, j], (visible & same).sum(1), seen * w
        ]
        change = np.c_[
            last, opened, last & ~seen, opened * kit, opened * close, opened * ally_live, (last & ~seen) * kit
        ]
        recovery = np.c_[oldflash, cleared, flash & ~oldflash, cleared * seen, cleared * kit]
        totals = np.c_[((pulse[:, :, :, q - 3 : q + 1].sum(3)) * same[:, :, None]).sum(1), t["step32"], t["loud32"]]
        mat = dict(
            body=body,
            glance=glance,
            change=change,
            recovery=recovery,
            motion=contrast(actual),
            prior=contrast(prior),
            other=contrast(other),
            fire=help_fire(q),
            lag=help_fire(q - 1),
            totals=totals,
            sound=heard(i, q),
            old=heard(i, q - 1),
            swap=heard(alt, q),
            rhythm=np.c_[
                prior[:, [0, 3, 4]], t["stopped"], t["stopped"] * seen, actual[:, 4] * opened, actual[:, 1] * opened
            ],
        )
        past = on[n - 1, group, i] if n else start[group, i]
        trace = np.vstack((start[group, i], on[: n + 2, group, i]))
        duration = trace[::-1].cumprod(axis=0).sum(0)
        clean = ~trace[:-1].any(0)
        t.update(duration=duration, clean_onset=clean & seen, censored=duration == len(trace))
        wrong = on[n, group, alt]
        t.update(
            older_seen=past, past_flash=oldflash, stable=prior[:, 4].astype(bool), moving=actual[:, 2].astype(bool)
        )

        def history(flag):
            open_flag = seen & ~flag
            return np.c_[
                flag,
                open_flag,
                flag & ~seen,
                open_flag * kit,
                open_flag * close,
                open_flag * ally_live,
                (flag & ~seen) * kit,
                actual[:, 4] * open_flag,
                actual[:, 1] * open_flag,
            ]

        mat["stale"] = history(past)
        mat["other_open"] = history(wrong)
        life = duration[:, None] == np.arange(2, 6)
        reveal = np.c_[
            life, duration >= 6, life * kit[:, None], life * actual[:, 4, None], seen & t["censored"], t["clean_onset"]
        ]
        mat["duration"] = reveal
        blocks.append(np.column_stack([v.astype(float) for v in mat.values()]))
        labels.append(u)
        tables.append(t)
        return mat

    for n, age in enumerate(AGES):
        mat = append_landmark(n, age)

    def combine(chunks):
        return {key: np.concatenate([a[key] for a in chunks]) for key in chunks[0]}

    start = 0
    ids = {}
    for key, v in mat.items():
        ids[key] = np.arange(start, start + v.shape[1])
        start += v.shape[1]
    forms = {"body": ids["body"]}
    parents = dict(
        glance="body",
        change="glance",
        recovery="change",
        motion="recovery",
        prior="recovery",
        other="recovery",
        fire="motion",
        lag="motion",
        totals="fire",
        sound="totals",
        old="totals",
        swap="totals",
        rhythm="sound",
    )
    for key, name in parents.items():
        forms[key] = np.r_[forms[name], ids[key]]
    forms["current"] = np.setdiff1d(forms["rhythm"], np.r_[ids["change"], ids["rhythm"][-2:]])
    forms["stale"] = np.r_[forms["current"], ids["stale"]]
    forms["other_open"] = np.r_[forms["current"], ids["other_open"]]
    forms["no_flash"] = np.setdiff1d(forms["rhythm"], ids["recovery"])
    forms["no_fire"] = np.setdiff1d(forms["rhythm"], ids["fire"])
    forms["stale_fire"] = np.r_[forms["no_fire"], ids["lag"]]
    forms["duration"] = np.r_[forms["rhythm"], ids["duration"]]
    return combine(tables), combine(labels), np.vstack(blocks), forms


def labels(t, u):
    age = t["age"]
    fire = u["fire"]
    end = age + 128
    injury = np.minimum(u["lag"], u["death"])
    delta = fire - age
    first = (fire < injury) & (fire <= end)
    counter = (u["answer"] < injury) & (u["answer"] <= end)
    caught = (u["lag"] < fire) & (u["lag"] <= end)
    return dict(
        instant=first & (delta <= 8),
        soon=first & (delta > 8) & (delta <= 32),
        slow=first & (delta > 32),
        late=first & (delta > 64),
        first=first,
        counter=counter,
        delayed=counter & (np.minimum(u["outgoing"], fire) > age + 32),
        now=counter & (u["answer"] <= age + 8),
        caught=caught,
        safe=first & (injury > end),
        cover=counter & (u["answer"] < u["ally_dead"]),
        support=first & (fire < u["ally_dead"]),
        reply=counter & (u["answer"] > u["ally_dead"]),
        deal=(u["outgoing"] < injury) & (u["outgoing"] <= end),
        death_risk=u["death"] <= end,
    )


def run():
    data = records()
    d = data[0]
    t, u, x, spec = arrays(*data)
    y = labels(t, u)
    y["win"] = d.win.to_numpy()[t["r"]] == (t["i"] < 5)
    raw = np.column_stack(list(y.values()))
    preds = fit(d, t["r"], x, raw, spec)
    p = {k: dict(zip(y, z.T, strict=True)) for k, z in preds.items()}
    for scores in p.values():
        scores["support"][~t["ally_live"]] = 0
        scores["cover"][~t["ally_live"]] = 0
        scores["reply"][~t["ally_live"]] = scores["counter"][~t["ally_live"]]
    won = y.pop("win")
    rows = []
    timing(d, t, u, y, p, won, rows)
    evaluate(d, t, u, y, p, rows)
    alerts(d, t, u, y, p["rhythm"], rows, "rhythm")
    saved = {f"current_{k}": v for k, v in p["current"].items()}
    saved.update({"run_" + k: v for k, v in p["duration"].items()})
    saved.update(hazards(d, t, u, x, spec, y, p, rows))
    np.savez_compressed(OUT / "yarnview-local.npz", **t, **u, **p["rhythm"], **saved)
    pd.DataFrame(rows).to_csv(OUT / "yarnview.csv", index=False, float_format="%.9g")


def evaluate(d, t, u, y, p, rows):
    r = t["r"]
    shown = t["seen"]
    pairs = [
        ("duration", "rhythm"),
        ("glance", "body"),
        ("change", "glance"),
        ("recovery", "change"),
        ("motion", "recovery"),
        ("motion", "prior"),
        ("motion", "other"),
        ("fire", "motion"),
        ("fire", "lag"),
        ("sound", "totals"),
        ("sound", "old"),
        ("sound", "swap"),
        ("rhythm", "sound"),
        ("rhythm", "current"),
        ("rhythm", "stale"),
        ("rhythm", "other_open"),
        ("rhythm", "no_flash"),
        ("rhythm", "no_fire"),
        ("rhythm", "stale_fire"),
    ]
    for group, m in dict(
        all=r >= 0,
        seen=shown,
        flash=t["flash"] | t["cleared"],
        unseen=~shown,
        opened=t["opened"],
        held=shown & t["prev_seen"],
        no_flash=shown & ~t["past_flash"],
        multi=t["multi"] & shown,
    ).items():
        ci = bootstrap(d, r[m])
        for target in ["instant", "soon", "first", "slow", "counter", "delayed", "caught", "win"]:
            if group not in ("all", "seen") and target not in ("instant", "soon", "first"):
                continue
            for model, ref in pairs:
                if group not in ("all", "seen") and ref not in (
                    "current",
                    "stale",
                    "other_open",
                    "no_flash",
                    "no_fire",
                ):
                    continue
                truth = (d.win.to_numpy()[r] == (t["i"] < 5)) if target == "win" else y[target]
                a = p[model][target][m]
                b = p[ref][target][m]
                v = (a - truth[m]) ** 2
                w = (b - truth[m]) ** 2
                rows.append(
                    dict(
                        scope=group,
                        target=target,
                        model=model,
                        ref=ref,
                        n=len(v),
                        rate=truth[m].mean(),
                        estimate=a.mean(),
                        brier=v.mean(),
                        baseline=w.mean(),
                        **ci(w - v),
                    )
                )


def alerts(d, t, u, y, p, rows, model):
    r = t["r"]
    cuts = dict(
        instant=[0.2, 0.3, 0.4],
        soon=[0.20, 0.30, 0.4],
        slow=[0.20, 0.25, 0.30],
        late=[0.15, 0.20],
        first=[0.5, 0.65, 0.80],
        counter=[0.15, 0.2, 0.25, 0.3],
        delayed=[0.08, 0.1],
        support=[0.3, 0.4, 0.5],
    )
    for group, mask in dict(all=r >= 0, blind=~t["seen"], fresh=t["opened"], held=t["seen"] & t["prev_seen"]).items():
        for target, limits in cuts.items():
            if group != "all" and target not in ("instant", "soon", "slow", "first"):
                continue
            if target not in p:
                continue
            score = p[target]
            available = mask & (t["ally_live"] if target == "support" else True)
            for cut in limits:
                k = take(t, available & (score >= cut), score)
                if len(k) < 25:
                    continue
                good = k[y[target][k]]
                if not len(good):
                    continue
                time = "answer" if target in ("counter", "delayed") else "fire"
                lag = u[time][good] - t["age"][good]
                rows.append(
                    dict(
                        scope="first_" + group,
                        target=target,
                        cut=cut,
                        model=model,
                        ref="calibration",
                        n=len(k),
                        observed=len(good),
                        false=len(k) - len(good),
                        rate=len(good) / len(k),
                        estimate=score[k].mean(),
                        possible=len(np.unique(r[available & y[target]])),
                        lead=np.median(lag) / 64,
                        opened=t["opened"][k].sum(),
                        shown=t["seen"][k].sum(),
                        alive=t["ally_live"][k].sum(),
                        **{a: b[k].sum() for a, b in y.items()},
                        **bootstrap(d, r[k])(y[target][k] - score[k]),
                    )
                )


def timing(d, t, u, y, p, won, rows):
    r = t["r"]
    seen = t["seen"]
    age = t["age"]
    duration = t["duration"]
    elapsed = u["fire"] - age
    first_seen = take(t, seen, np.zeros(len(r)))
    once = np.zeros(len(r), bool)
    once[first_seen] = True
    masks = dict(
        new=t["opened"],
        clean=t["clean_onset"],
        held=duration >= 2,
        twice=duration == 2,
        three=duration == 3,
        long=duration >= 4,
        hidden=(duration == 0) & ~t["prev_seen"],
        lost=~seen & t["prev_seen"],
        positive=t["flash"],
        cleared=t["cleared"],
        uncovered=t["cleared"] & seen,
        opened_clear=t["opened"] & ~t["past_flash"],
        peer=t["peer_shots"] > 0,
        ally=t["ally_shots"] > 0,
        steps=t["steps"],
        loud=t["loud"],
        first_open=once & t["opened"],
        first_held=once & ~t["opened"],
    )
    for name, m in masks.items():
        k = np.flatnonzero(m)
        ci = bootstrap(d, r[k])
        for key in ("instant", "soon", "first", "counter", "slow"):
            a = y[key][k]
            b = p["duration"][key][k]
            rows.append(
                dict(
                    scope="state_" + name,
                    model="duration",
                    target=key,
                    ref="calibration",
                    n=len(k),
                    estimate=b.mean(),
                    observed=a.sum(),
                    rate=a.mean(),
                    **ci(a - b),
                )
            )
        if name not in ("new", "held", "clean", "first_open", "first_held"):
            continue
        for start, end in [
            (1, 4),
            (5, 8),
            (9, 12),
            (13, 16),
            (17, 20),
            (21, 24),
            (25, 28),
            (29, 32),
            (33, 64),
            (65, 128),
        ]:
            success = m & y["first"] & (elapsed >= start) & (elapsed <= end)
            rows.append(
                dict(
                    scope="time_" + name,
                    target="first",
                    n=len(k),
                    observed=success.sum(),
                    cut=start,
                    stop=end,
                    rate=success.sum() / len(k),
                )
            )
    for key, cut in [("instant", 0.4), ("soon", 0.3), ("slow", 0.3), ("counter", 0.3)]:
        v = p["rhythm"][key]
        k = take(t, v >= cut, v)
        for group, active in dict(
            all=r >= 0, first=y["first"], counter=y["counter"], caught=y["caught"], miss=~y[key]
        ).items():
            a = k[active[k]]
            if len(a) < 20:
                continue
            pred = p["rhythm"]["win"][a]
            rows.append(
                dict(
                    scope="win_" + group,
                    target=key,
                    model="rhythm",
                    ref="win",
                    n=len(a),
                    observed=won[a].sum(),
                    cut=cut,
                    estimate=pred.mean(),
                    rate=won[a].mean(),
                    **bootstrap(d, r[a])(won[a] - pred),
                )
            )
    match(d, t, u, y, p, once, rows)


def match(d, t, u, y, p, once, rows):
    # Both groups show potential contact now. Match within a recorded
    # series on age, side, ally status, equipment and coarse movement.
    r = t["r"]
    seen = t["seen"]
    fresh = t["opened"]
    series = d.series.to_numpy()[r]
    z = np.column_stack(
        [
            series.astype(str),
            t["age"].astype(str),
            t["ally_live"].astype(str),
            (t["i"] < 5).astype(str),
            t["ready"].astype(str),
        ]
    )
    features = np.c_[
        np.log1p(t["gap"]) / 2,
        t["health"] / 100,
        t["speed"],
        t["turn"] / 30,
        t["step32"] / 4,
        t["loud32"] / 4,
        t["peer_shots"] > 0,
        t["ally_shots"] > 0,
    ]
    for name, m in dict(all=seen, first=once, clean=seen & ~t["past_flash"] & t["ready"]).items():
        k = np.flatnonzero(m)
        pair = []
        for g in pd.DataFrame(z[k]).groupby(list(range(z.shape[1]))).indices.values():
            a = k[g[fresh[k[g]]]]
            b = k[g[~fresh[k[g]]]]
            if not len(a) or not len(b):
                continue
            distance = np.linalg.norm(features[a, None, :] - features[None, b, :], axis=2)
            distance[r[a, None] == r[None, b]] = np.inf
            while distance.min() < 1.2:
                i, j = np.unravel_index(distance.argmin(), distance.shape)
                pair.append([a[i], b[j]])
                distance[i] = np.inf
                distance[:, j] = np.inf
        if len(pair) < 20:
            continue
        a, b = np.asarray(pair).T
        assert np.all(series[a] == series[b])
        ci = bootstrap(d, r[a])
        for key in ("instant", "soon", "first", "counter"):
            delta = y[key][a].astype(float) - y[key][b]
            for model in ("raw", "current", "rhythm"):
                adj = np.zeros(len(a)) if model == "raw" else p[model][key][a] - p[model][key][b]
                rows.append(
                    dict(
                        scope="matched_" + name,
                        target=key,
                        model=model,
                        ref="held",
                        n=len(a),
                        rate=y[key][a].mean(),
                        baseline=y[key][b].mean(),
                        estimate=adj.mean(),
                        **ci(delta - adj),
                    )
                )


def hazards(d, t, u, x, forms, y, p, rows):
    # No realized fire or future contact in the call rule. Preserve the
    # same eventual probability across all timing distributions.
    r = t["r"]
    lead = u["fire"] - t["age"]
    target = np.arange(16) == ((lead - 1) // 8)[:, None]
    target &= y["first"][:, None]
    assert np.array_equal(target.any(1), y["first"])
    risk = p["rhythm"]["first"]
    spec = {k: forms[k] for k in ["motion", "current", "stale", "other_open", "rhythm", "duration"]}
    spec["pooled"] = np.array([0])
    timers = fit(d, r, x, target, spec)
    costs = {}
    for key, value in timers.items():
        total = value.sum(1, keepdims=True)
        weights = np.divide(value, total, out=np.full_like(value, 1 / 16), where=total > 0)
        value[:] = weights * risk[:, None]
        np.testing.assert_allclose(value.sum(1), risk)
        costs[key] = np.square(value - target).sum(1) + np.square(risk - y["first"])
    once = take(t, t["seen"], np.zeros(len(r)))
    first = np.zeros(len(r), bool)
    first[once] = True
    for name, m in dict(
        all=r >= 0, seen=t["seen"], fresh=t["opened"], held=t["duration"] >= 2, first=first, hidden=~t["seen"]
    ).items():
        ci = bootstrap(d, r[m])
        for key, ref in [
            ("rhythm", "current"),
            ("rhythm", "stale"),
            ("rhythm", "other_open"),
            ("rhythm", "motion"),
            ("rhythm", "pooled"),
            ("duration", "rhythm"),
        ]:
            v = costs[key][m]
            w = costs[ref][m]
            rows.append(
                dict(
                    scope="clock_" + name,
                    model=key,
                    target="time",
                    ref=ref,
                    n=len(v),
                    brier=v.mean(),
                    baseline=w.mean(),
                    **ci(w - v),
                )
            )
    for key in ("rhythm", "duration", "current"):
        pred = timers[key]
        for skip in (0, 1, 4):
            guess = pred[:, skip:].argmax(1) + skip
            score = pred[np.arange(len(r)), guess]
            for cut in [0.2, 0.30, 0.40] if skip == 0 else [0.10, 0.20, 0.25] if skip == 1 else [0.04, 0.05, 0.06]:
                k = take(t, score >= cut, score)
                if len(k) < 25:
                    continue
                actual = target[k, guess[k]]
                a = k[actual]
                ci = bootstrap(d, r[k])
                rows.append(
                    dict(
                        scope="clock_call_" + str(skip),
                        model=key,
                        target="time",
                        ref="calibration",
                        n=len(k),
                        cut=cut,
                        rate=actual.mean(),
                        estimate=score[k].mean(),
                        observed=len(a),
                        false=len(k) - len(a),
                        first=y["first"][k].sum(),
                        lead=np.median(lead[a]) / 64 if len(a) else np.nan,
                        instant=(guess[k] == 0).sum(),
                        soon=(guess[k] == 1).sum(),
                        **ci(actual - score[k]),
                    )
                )
    return dict(tick_p=timers["rhythm"], none=1 - risk)


if __name__ == "__main__":
    run()
