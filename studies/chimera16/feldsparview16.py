"""Feldspar. Distinguish a new sustained turn from a trajectory in progress.

Primary: given a newly available lateral sound proxy, predict absolute
sign of a 12..150 degree yaw change by +16 ticks, with that same sign
and size range at +24. Compare hearing proxy side with identical unsigned
controls among settled listeners, each of the four preceding eight-tick
yaw increments no larger than five degrees through decision. Evaluate
steps and gunfire separately. No attribution of intent or actual hearing.
The bearing is frozen relative to the last yaw strictly BEFORE the event
bin. This avoids defining the cue's side using future rotation.

Start with Beryl's friendly teams having no current possible screen
32 ticks after a firearm kill. At 32,40,48,56,64 ticks since kill,
seek each listener's first lateral report after three report-free
eight-tick bins. No personal gunshot in the latest four bins, no
intervening death, no team screen acquisition yet. Require one lateral
quadrant for the latest bin. No conditioning on future actions or life.
"any" relaxes only the silence rule. Only friendly telemetry, previous
possible screens and coarse anonymous reports are retained as features.
Approximate 1100 and 2000 unit ranges for step messages and discharges
respectively, positions interpolated within bins, with in-range friendly
reports removing that channel for the bin. Neither passive occlusion nor
masking, panning, footsteps actually played or perception are measured.

Trajectory gain = mean toward minus away (no turn counts as zero).
The prior 24 tick trajectory ends before the acoustic bin; using the
ending yaw to locate a report can induce mechanical pretrend, so that
difference alone cannot identify a reaction. Silent comparisons give
the same side to a matched earlier or later round in the same arena.
Strict tests hold out both teams, event and map. Score gains are
reference loss minus model loss, summed 3-way Brier for turn, binary
for secondary outcomes. Nomination is by held Beryl first-observer
score at +32; slicing only. Calls select first per side-round crossing
a threshold on turn probability toward the proxy. Even the control
policy sees which side to score but its yaw model has no bearing.
Call gain = precision minus mean probability. Series intervals hold
predictions fixed, no multiple comparison adjustment.

A clean turn precedes any new gunfire, opposing gun damage or estimated
team sight through 24 ticks. Next screen names the unique first on
the team at ticks 25..64. Effective adds a gunshot, HP against a screened
opponent and survival to one second after sight or earlier round end.
Consequences through three seconds from pause except trades (+2s from
a gun death), and win. Late damage needs a full second before any new
gunfire, gun damage or team sight. Updated scores at +24 use only
remaining live, active, clean cases with the same three-second endpoint.
The lead target there requires an additional full second free of new gun
action before dealing firearm damage. All outcomes are associations.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from citrinebank16 import load
from citrineview16 import signs
from dolomiteview16 import prepare as screen_model
from history16 import OUT, development
from rotateroute16 import bootstrap
from varisciteview16 import logistic


def normalize(delta):
    return (delta + 180) % 360 - 180


def category(angle):
    return np.sign(angle).astype(int) * (np.abs(angle) >= 12) * (np.abs(angle) <= 150)


def grid(z):
    parts = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f, np.load(OUT / f"camelliacue-{k}-local.npz") as a:
            np.testing.assert_array_equal(f["ix"], a["ix"])
            parts.append((f["kills"][:, :2], f["x"][:, 3:], a["remaining"]))
    index = pd.MultiIndex.from_arrays(np.concatenate([p[0] for p in parts]).T)
    unique = ~index.duplicated(keep=False)
    ids = index[unique].get_indexer(pd.MultiIndex.from_arrays([z["r"], z["tick"] - 32]))
    assert ids.min() >= 0
    take, b, inv = np.unique(ids, return_index=True, return_inverse=True)
    poses = np.concatenate([p[1] for p in parts])[unique][take]
    remaining = np.concatenate([p[2] for p in parts])[unique][take]
    np.testing.assert_array_equal(z["past"], poses[inv[z["g"]], :5, z["slot"]])
    return poses, remaining, b, inv


def reports(z, poses, b):
    # Only events through the end of their own bin are used. Never
    # retain source identity, exact bearing, positions or range.
    raw = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(raw[:, 0], [z["r"][b], z["r"][b] + 1])
    n = len(b)
    notes = np.zeros((n, 10, 8, 2, 4), bool)
    own = np.zeros((n, 10, 8, 2), bool)
    death = np.full(n, 999)
    last = np.full((n, 10, 8), -1)
    for h, (l, u) in enumerate(zip(lo, hi, strict=True)):
        _, tick, src, _, gun, kind, _ = raw[l:u].T
        dt = tick - z["tick"][b[h]] + 32
        death[h] = dt[(kind == 1) & (dt > 0)].min(initial=999)
        weapon = (kind == 2) & (gun == 1)
        good = (dt > 0) & (dt <= 64) & (src >= 0) & ((kind == 3) | weapon)
        if not good.any():
            continue
        j = src[good]
        c = weapon[good].astype(int)
        m = (dt[good] - 1) // 8
        own[h, j, m, c] = True
        frac = (dt[good] - 8 * m)[:, None, None] / 8
        xyz = poses[h, m, :, :3] * (1 - frac) + poses[h, m + 1, :, :3] * frac
        vec = xyz[np.arange(len(j)), j, None] - xyz
        ears = np.arange(10)
        near = (np.linalg.norm(vec, axis=-1) <= np.where(c, 2000, 1100)[:, None]) & (ears != j[:, None])
        group = (m[:, None] + 8 * c[:, None]) * 10 + ears
        ally = ears // 5 == j[:, None] // 5
        clean = np.bincount(group[near & ally], minlength=160) == 0
        event, listener = np.where(near & clean[group])
        direction = np.rad2deg(np.arctan2(vec[event, listener, 1], vec[event, listener, 0]))
        angle = direction - poses[h, m[event], listener, 3]
        side = (((angle + 45) % 360) // 90).astype(int)
        notes[h, listener, m[event], c[event], side] = True
        np.maximum.at(last[h], (listener, m[event]), dt[good][event])
    return notes, own, death, last


def build(z):
    poses, remaining, b, inv = grid(z)
    notes, own, death, last = reports(z, poses, b)
    i = z["slot"]
    team = z["g"]
    k = inv[team]
    bits = notes[k, i]
    pulse = own[k, i]
    allowed = death[k] > 32
    np.testing.assert_array_equal(bits[:, :4].any(-1)[:, ::-1].transpose(0, 2, 1), z["cue"].any(-1))
    found = np.zeros(len(i), int)
    occasional = np.zeros(len(i), int)
    silent = np.zeros((5, len(i)), int)
    for end in range(4, 9):
        tick = 8 * end
        valid = allowed & (remaining[k] > tick) & (death[k] > tick) & (z["lag"][team] > tick - 32)
        hist = poses[k, end - 4 : end + 1, i]
        tracked = (
            (hist[:, :, 5] > 0).all(1)
            & (np.linalg.norm(hist[:, :, :3], axis=2) > 1).all(1)
            & (np.linalg.norm(np.diff(hist[:, :, :3], axis=1), axis=2).max(1) <= 100)
        )
        valid &= tracked & ((poses[k, 4 : 1 + end, :, 5] > 0) == (poses[k, 4:5, :, 5] > 0)).all((1, 2))
        cue = signs(bits[:, end - 1])
        possible = valid & (cue != 0) & ~pulse[:, end - 4 : end, 1].any(1)
        quiet = ~bits[:, end - 4 : end - 1].any((1, 2, 3))
        silent[end - 4, valid & quiet & ~bits[:, end - 1].any((1, 2)) & ~pulse[:, end - 4 : end, 1].any(1)] = end
        found[(found == 0) & possible & quiet] = end
        occasional[(occasional == 0) & possible] = end
    # Keep a second event set with repeated reports as a sensitivity;
    # no choice between clocks depends on a future action.
    return poses, remaining, inv, bits, pulse, last[k, i], found, occasional, silent


def panel(z, bank, which):
    poses, remaining, inv, bits, pulse, last, *choices = bank
    sample = np.flatnonzero(choices[which] > 0)
    end = choices[which][sample]
    g = z["g"][sample]
    i = z["slot"][sample]
    k = inv[g]
    t = z["tick"][g] + 8 * end - 32
    r = z["r"][g]
    length = len(g)
    x = z["x"][sample]
    # The only poses used to build inputs are through decision.
    hist = poses[k[:, None], end[:, None] + np.arange(-4, 1), i[:, None]]
    assert (hist[:, :, 5] > 0).all()
    now = hist[:, 4]
    yaw = hist[:, :, 3]
    change = normalize(np.diff(yaw, axis=1))
    prior = normalize(yaw[:, 2] - yaw[:, 0])
    before = normalize(yaw[:, 4] - yaw[:, 2])
    settled = np.abs(change).max(1) <= 5
    frame = np.deg2rad(yaw[:, 3])

    def sideways(v):
        return np.cos(frame) * v[:, 1] - np.sin(frame) * v[:, 0]

    move = now[:, :2] - hist[:, 2, :2]
    speed = np.linalg.norm(move, axis=1)
    lateral = sideways(move)
    q = bits[sample, end - 1]
    sign = signs(q)
    assert (sign != 0).all()
    channel = q.any(2)
    peer = z["peer"][sample]
    friend = signs(bits[peer, end - 1])
    earlier = signs(bits[sample[:, None], end[:, None] + np.arange(-4, -1)])
    latest = 8 * end - last[sample, end - 1]
    assert ((latest >= 0) & (latest <= 7)).all()
    # Future samples never fed to the regressions.
    future = poses[k[:, None], end[:, None] + np.arange(1, 5), i[:, None]]
    good = (future[:, :, 5] > 0) & (np.linalg.norm(future[:, :, :3], axis=2) > 1)
    dy = normalize(future[:, :, 3] - yaw[:, 4, None])
    labels = category(dy) * good
    sustained = labels[:, 1] * (labels[:, 1] == labels[:, 2])
    delay = z["lag"][g] - (8 * end - 32)
    contact = (z["name"][g] == i) & (delay > 24) & (delay <= 64)
    success = contact & z["target_survive"][g]
    scopes = dict(
        all=g >= 0,
        settled=settled,
        stable=settled & (speed < 20),
        still=settled & (np.abs(lateral) < 10) & (now[:, 14] <= 0) & ~z["screens"][sample].any(1),
        continuing=category(before) == sign,
        already_moving=sign * lateral >= 20,
        step=channel[:, 0] & ~channel[:, 1],
        gun=channel[:, 1] & ~channel[:, 0],
        both=channel.all(1),
        immediately=end == 4,
        later=end > 4,
    )
    for key in ("step", "gun"):
        scopes[key + "_settled"] = scopes[key] & settled
    # Forecasts from Beryl's fixed +32 clock are for held slicing
    # only, never inputs to any subsequent fit.
    scopes["named"] = z["nominated"][g] == i
    scopes["named_settled"] = scopes["named"] & settled
    scopes["named_call"] = scopes["named"] & (z["confidence"][g] >= 0.15)
    movement = hist[:, 1:, :2] - hist[:, :-1, :2]
    left = np.stack([-np.sin(frame), np.cos(frame)], axis=1)
    forward = np.stack([np.cos(frame), np.sin(frame)], axis=1)
    side = (left[:, None] * movement).sum(2)
    ahead = (forward[:, None] * movement).sum(2)
    energy = normalize(yaw[:, 3] - yaw[:, 0])
    no_momentum = (sign * lateral < 10) & (sign * before < 5) & (sign * change[:, 3] < 3)
    scopes["no_momentum"] = no_momentum
    scopes["motionless"] = settled & (np.abs(lateral) < 5) & (np.abs(before) < 3) & (speed < 20)
    scopes["static_yaw"] = np.abs(change).max(1) <= 1
    scopes["static_step"] = scopes["static_yaw"] & scopes["step"]
    scopes["static_gun"] = scopes["static_yaw"] & scopes["gun"]
    scopes["no_sweep"] = (
        settled & (np.abs(normalize(yaw[:, 0] - yaw[:, 4])) < 3) & (np.abs(before) < 3) & (np.abs(prior) < 3)
    )
    scopes["only_right"] = sign == -1
    scopes["only_left"] = sign == 1
    # Deliberately strip quadrant. Normalized increments represent
    # preexisting turning and movement trends, including the cue bin.
    controls = np.c_[
        np.ones(length),
        end / 8,
        latest / 8,
        channel,
        z["size"][g] / 5,
        z["side"][g],
        x[:, 3],
        x[:, 4],
        now[:, 5] / 100,
        now[:, 7] / 5000,
        now[:, 8] > 0,
        now[:, 9],
        now[:, 10],
        now[:, 14] > 0,
        z["screens"][sample].any(1),
        pulse[sample[:, None], end[:, None] + np.arange(-4, 0), 0].any(1),
        np.sin(frame),
        np.cos(frame),
        side / 32,
        ahead / 32,
        np.sin(np.deg2rad(change)),
        np.cos(np.deg2rad(change)),
        np.clip(change / 12, -1, 1),
        np.abs(change).max(1) / 90,
        settled,
        speed / 60,
        category(energy),
        category(before),
        lateral / 60,
    ]
    data = dict(
        r=r,
        g=g,
        i=i,
        row=sample,
        tick=t,
        end=end,
        lag=delay,
        before=before,
        prior=prior,
        change=change,
        sign=sign,
        speed=speed,
        lateral=lateral,
        settled=settled,
        channel=channel,
        age=latest,
        turn=labels,
        outcome=sustained,
        contact=contact,
        success=success,
        scopes=scopes,
        dy=dy,
    )
    print("cohort", which, [(name, int(mask.sum())) for name, mask in scopes.items()], flush=True)
    # Negative timing contrast, the same duration entirely before
    # the acoustic bin. Do not contrast in a stratum selected by it.
    a, b = category(prior), category(energy)
    data["pre"] = a * (a == b)
    data["available"] = good[:, :3].all(1) & (t - z["tick"][g] + 32 + 24 < remaining[k])
    data["motion"] = normalize(dy[:, :3])
    data.update(location=now[:, :3], controls=controls, peer=friend, stale=earlier, xy=now[:, :2], yaw=yaw[:, 3])
    return data


def nominate(d, z):
    scores = screen_model(d, z)
    p = np.zeros((len(z["r"]), 5))
    for train, test in zip(z["train_strict"], z["test_strict"], strict=True):
        p[test] = scores(train, test)[:, :, 0]
    z.update(nominated=5 * z["side"] + p.argmax(1), confidence=p.max(1))


def effects(z, t):
    raw = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(raw[:, 0], [t["r"], t["r"] + 1])
    n = len(lo)
    first, shoot, damage, incoming, fall, kill, reply = np.full((7, n), 999)
    for j, (l, u) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, k, gun, kind, hp = raw[l:u].T
        actor = t["i"][j]
        dt = tick - t["tick"][j]
        weapon = gun == 1
        oppose = (i >= 0) & (k >= 0) & (i // 5 != k // 5)
        wound = weapon & oppose & (kind == 0) & (hp > 0)
        valid = (dt > 0) & (dt <= 192)
        shot = weapon & (kind == 2)
        first[j] = dt[valid & (shot | wound)].min(initial=999)
        shoot[j] = dt[valid & shot & (i == actor)].min(initial=999)
        damage[j] = dt[valid & wound & (i == actor)].min(initial=999)
        incoming[j] = dt[valid & wound & (k == actor)].min(initial=999)
        fall[j] = dt[valid & (kind == 1) & (k == actor)].min(initial=999)
        death = (kind == 1) & oppose & weapon
        kill[j] = dt[valid & death & (i == actor)].min(initial=999)
        drop = np.flatnonzero(valid & death & (k == actor))
        if len(drop) == 1:
            src = i[drop[0]]
            trade = (dt > fall[j]) & (dt <= fall[j] + 128) & death & (k == src) & (i != actor)
            reply[j] = dt[trade].min(initial=999)
    t.update(first=first, shoot=shoot, damage=damage, incoming=incoming, fall=fall, kill=kill, reply=reply)
    t["clean"] = (t["lag"] > 24) & (first > 24)
    t["warning"] = (t["lag"] >= 64) & (first >= 64)
    t["win"] = z["win"][t["g"]]


def predict(z, t, split):
    # Independent mass and direction. Estimate direction given that a
    # qualifying turn happens only inside training folds.
    a = t["sign"]
    body = t["controls"]
    turn = t["outcome"]
    motion = t["before"]

    def extra(q):
        return np.c_[q, q[:, None] * t["channel"], q * t["settled"], q * (t["speed"] / 60), q * (t["age"] / 8)]

    partner = t["peer"]
    # Synthetic fair-coin placebo for comparison only.
    # Use no outcomes, predictions or future times for this operation.
    pseudo = np.random.default_rng(120).choice([-1, 1], len(a))
    designs = dict(
        control=body,
        signed=np.c_[body, extra(a)],
        peer=np.c_[body, extra(partner)],
        random=np.c_[body, extra(pseudo)],
        prior=np.c_[body, extra(category(motion))],
        stale=np.c_[body, extra(t["stale"])],
    )
    values = {k: np.zeros((len(a), 3)) for k in designs}
    plans = z["train_" + split], z["test_" + split]
    for fit, test in zip(*plans, strict=True):
        tr, te = fit[t["g"]], test[t["g"]]
        if not te.any():
            continue
        mass = logistic(body, tr, turn != 0, te)
        for k, x in designs.items():
            left = logistic(x, tr & (turn != 0), turn > 0, te)
            values[k][te] = np.c_[mass * (1 - left), 1 - mass, mass * left]
    for value in values.values():
        np.testing.assert_allclose(value.sum(1), 1)
    return values


def audit(d, t, cohort, rows):
    sign = t["sign"]
    axis = t["outcome"] * sign
    before = t["pre"] * sign
    flags = t["scopes"]
    # No action or episode is filtered by a future outcome in the
    # forecast. These trajectory associations are retrospective only.
    for key, scope in flags.items():
        if not scope.any():
            continue
        ci = bootstrap(d, t["r"][scope])
        rows.append(
            dict(
                cohort=cohort,
                task="trajectory",
                scope=key,
                n=scope.sum(),
                toward=(axis[scope] > 0).sum(),
                away=(axis[scope] < 0).sum(),
                earlier_toward=(before[scope] > 0).sum(),
                earlier_away=(before[scope] < 0).sum(),
                by8=(t["turn"][scope, 0] == sign[scope]).sum(),
                by16=(t["turn"][scope, 1] == sign[scope]).sum(),
                clean_turn=((axis > 0) & t["clean"] & scope).sum(),
                clean_away=((axis < 0) & t["clean"] & scope).sum(),
                delayed_turn=((axis > 0) & (np.abs(t["dy"][:, 0]) < 5) & scope).sum(),
                delayed_away=((axis < 0) & (np.abs(t["dy"][:, 0]) < 5) & scope).sum(),
                **ci(axis[scope]),
            )
        )
        if key in ("all", "gun", "step"):
            rows.append(
                dict(cohort=cohort, task="change_vs_pre", scope=key, n=scope.sum(), **ci((axis - before)[scope]))
            )
    for key in ("all", "settled", "continuing", "gun_settled", "step_settled", "named"):
        for state, mask in (("toward", axis > 0), ("away", axis < 0), ("none", axis == 0)):
            v = flags[key] & mask
            if not v.any():
                continue
            rows.append(
                dict(
                    cohort=cohort,
                    task="consequence",
                    scope=key,
                    model=state,
                    n=v.sum(),
                    seen=t["contact"][v].sum(),
                    effective=t["success"][v].sum(),
                    late_damage=(t["warning"] & (t["damage"] < 999) & v).sum(),
                    fire=(t["shoot"][v] < 999).sum(),
                    damage=(t["damage"][v] < 999).sum(),
                    deaths=(t["fall"][v] < 999).sum(),
                    traded=(t["reply"][v] < 999).sum(),
                    kills=(t["kill"][v] < 999).sum(),
                    wins=t["win"][v].sum(),
                )
            )
    if cohort == "fresh":
        for source in ("gun", "step"):
            for h in np.flatnonzero(
                flags["settled"] & flags[source] & (axis > 0) & (t["contact"] | ((t["damage"] < 999) & t["warning"]))
            )[:3]:
                m = d.iloc[t["r"][h]]
                print(
                    "example",
                    source,
                    m["map"],
                    m["round"],
                    "r",
                    t["r"][h],
                    "tick",
                    t["tick"][h],
                    "slot",
                    t["i"][h] + 1,
                    "side",
                    sign[h],
                    "age",
                    t["age"][h],
                    "past",
                    t["change"][h],
                    "yaw",
                    t["dy"][h, :3],
                    "first/lead/HP/fall/win/effective",
                    *(t[k][h] for k in ("first", "lag", "damage", "fall", "win", "success")),
                )


def forecast(d, t, cohort, split, p, rows):
    sign = t["sign"]
    truth = t["outcome"]
    err = {k: np.square(value - np.eye(3)[truth + 1]).sum(1) for k, value in p.items()}
    info = dict(cohort=cohort, split=split)
    for key in (
        "all",
        "settled",
        "stable",
        "continuing",
        "gun_settled",
        "step_settled",
        "named",
        "named_settled",
        "motionless",
        "static_yaw",
        "static_step",
        "static_gun",
        "no_sweep",
    ):
        mask = t["scopes"][key]
        if split != "strict" and key not in ("all", "settled"):
            continue
        ci = bootstrap(d, t["r"][mask])
        for ref in ("control", "prior", "peer", "random", "stale"):
            if cohort == "fresh" and ref == "stale":
                continue
            rows.append(
                dict(
                    **info,
                    task="brier",
                    scope=key,
                    model="signed",
                    ref=ref,
                    n=mask.sum(),
                    loss=err["signed"][mask].mean(),
                    **ci((err[ref] - err["signed"])[mask]),
                )
            )
    if split != "strict":
        return
    for key in ("all", "settled", "named"):
        for method in ("control", "signed"):
            prob = p[method][np.arange(len(sign)), 1 + sign]
            for threshold in (0, 0.1, 0.15, 0.2, 0.3, 0.4):
                idx = first(2 * t["r"] + t["i"] // 5, t["tick"], prob, t["scopes"][key] & (prob >= threshold))
                if not len(idx):
                    continue
                y = truth[idx] == sign[idx]
                rows.append(
                    dict(
                        **info,
                        task="first_calls",
                        scope=key,
                        model=method,
                        cut=threshold,
                        n=len(idx),
                        predicted=prob[idx].mean(),
                        precision=y.mean(),
                        toward=y.sum(),
                        away=(truth[idx] == -sign[idx]).sum(),
                        settled=t["settled"][idx].sum(),
                        clean_turn=(y & t["clean"][idx]).sum(),
                        seen=(t["contact"][idx] & y).sum(),
                        effective=(t["success"][idx] & y).sum(),
                        late_damage=(y & t["warning"][idx] & (t["damage"][idx] < 999)).sum(),
                        **bootstrap(d, t["r"][idx])(y - prob[idx]),
                    )
                )


def updates(d, t, z, cohort, rows):
    # Secondary: reset the clock at +24. Freeze screen and no-fire
    # eligibility before scoring outcomes. Estimate value of the
    # actual turn and bearing alignment vs generic movement response.
    keep = t["available"] & t["clean"]
    base = np.c_[t["controls"], t["sign"], t["sign"][:, None] * t["channel"]]
    dy = t["motion"]
    turn = t["outcome"]
    motion = np.c_[base, np.clip(dy / 30, -1, 1), np.abs(dy) / 180, turn, turn != 0]

    def facing(a):
        return np.c_[motion, a * turn, (a * turn)[:, None] * t["channel"], np.clip(dy / 30, -1, 1) * a[:, None]]

    designs = dict(frozen=base, motion=motion, updated=facing(t["sign"]), peer=facing(t["peer"]))
    targets = dict(
        next_screen=t["contact"],
        effective=t["success"],
        harm=t["damage"] < 999,
        safe_damage=(t["damage"] < 999) & (t["fall"] == 999),
        hit=t["incoming"] < 999,
        lead=(t["first"] >= 88) & (t["damage"] < 999),
        win=t["win"],
    )
    ci = bootstrap(d, t["r"][keep])
    for outcome, label in targets.items():
        if label[keep].sum() < 10:
            continue
        pred = {name: np.zeros(len(label)) for name in designs}
        for fit, test in zip(z["train_strict"], z["test_strict"], strict=True):
            tr, te = fit[t["g"]] & keep, test[t["g"]] & keep
            if not te.any():
                continue
            for name, x in designs.items():
                pred[name][te] = logistic(x, tr, label, te)
        loss = {name: np.square(p[keep] - label[keep]) for name, p in pred.items()}
        for ref in ("motion", "frozen", "peer"):
            rows.append(
                dict(
                    task="updated",
                    scope=outcome,
                    split="strict",
                    cohort=cohort,
                    n=keep.sum(),
                    hits=label[keep].sum(),
                    model="updated",
                    ref=ref,
                    loss=loss["updated"].mean(),
                    predicted=pred["updated"][keep].mean(),
                    **ci(loss[ref] - loss["updated"]),
                )
            )


def silent_contrast(d, t, z, bank, rows):
    # Retrospective negative control. Match a quiet player with the
    # same map, team side and similar stance in another round. Freeze
    # pseudo-side to the treated player's bin. No anonymous reports in either channel
    # across the four bins of the silent reference.
    # Grouping within series keeps resampled pairs together.
    from scipy.spatial import cKDTree

    poses, _, inv, _, _, _, _, _, silent = bank
    b, s = np.nonzero(silent)
    g = z["g"][s]
    i = z["slot"][s]
    k = inv[g]
    end = b + 4
    hist = poses[k[:, None], end[:, None] + np.arange(-4, 1), i[:, None]]
    yaw = hist[:, :, 3]
    steady = np.abs(normalize(np.diff(yaw, axis=1))).max(1) <= 5
    angle = np.deg2rad(yaw[:, 3])
    motion = hist[:, 4, :2] - hist[:, 2, :2]
    side = -np.sin(angle) * motion[:, 0] + np.cos(angle) * motion[:, 1]
    speed = np.linalg.norm(motion, axis=1)
    # Outcomes are read only for the matched contrast.
    future = poses[k[:, None], end[:, None] + np.array([2, 3]), i[:, None]]
    turns = category(normalize(future[:, :, 3] - yaw[:, 4, None])) * (future[:, :, 5] > 0)
    actual = turns[:, 0] * (turns[:, 0] == turns[:, 1])
    ref = z["r"][g]
    arena = d["map"].to_numpy()
    series = d.series.to_numpy()
    slots = t["i"]
    result = []
    for key in np.unique(arena[ref]):
        pool = np.flatnonzero(steady & (arena[ref] == key))
        tree = cKDTree(hist[pool, 4, :3])
        h = np.flatnonzero(t["settled"] & (arena[t["r"]] == key))
        for j, candidates in zip(h, tree.query_ball_point(t["location"][h], 400), strict=True):
            ids = pool[candidates]
            if not len(ids):
                continue
            distance = np.linalg.norm(hist[ids, 4, :3] - t["location"][j], axis=1)
            da = np.abs(normalize(yaw[ids, 3] - t["yaw"][j]))
            dv = np.abs(side[ids] - t["lateral"][j])
            ds = np.abs(speed[ids] - t["speed"][j])
            cost = distance / 225 + da / 20 + dv / 17 + ds / 22 + np.abs(end[ids] - t["end"][j]) / 6
            valid = (i[ids] // 5 == slots[j] // 5) & (ref[ids] != t["r"][j]) & (da <= 30) & (dv <= 25) & (ds <= 30)
            for mode, selection in (
                ("matched", valid),
                ("close", valid & (da <= 15) & (distance <= 200) & (dv <= 16)),
                ("within_series", valid & (series[ref[ids]] == series[t["r"][j]])),
            ):
                if not selection.any():
                    continue
                v = np.argmin(np.where(selection, cost, np.inf))
                result.append((mode, j, ids[v], distance[v], da[v]))
    matches = pd.DataFrame(result, columns=["mode", "treated", "reference", "distance", "angle"])
    for mode, part in matches.groupby("mode"):
        for tag in ("all", "step", "gun"):
            selected = part[t["scopes"][tag][part.treated.to_numpy()]]
            a = selected.treated.to_numpy()
            b = selected.reference.to_numpy()
            if len(a) < 10:
                continue
            real = t["outcome"][a] * t["sign"][a]
            sham = actual[b] * t["sign"][a]
            cols = dict(
                cohort="fresh",
                task="silent",
                scope=tag,
                model=mode,
                n=len(a),
                toward=(real > 0).sum(),
                away=(real < 0).sum(),
                quiet_toward=(sham > 0).sum(),
                quiet_away=(sham < 0).sum(),
                distinct=len(np.unique(b)),
                distance=selected.distance.median(),
                yaw_gap=selected.angle.median(),
            )
            diff = real - sham
            if mode == "within_series":
                cols.update(bootstrap(d, t["r"][a])(diff))
            else:
                cols.update(gain=diff.mean())
            rows.append(cols)


def main():
    d = development()[0]
    z = load()
    bank = build(z)
    nominate(d, z)
    rows = []
    for which, cohort in enumerate(("fresh", "any")):
        t = panel(z, bank, which)
        effects(z, t)
        audit(d, t, cohort, rows)
        if not which:
            silent_contrast(d, t, z, bank, rows)
        for split in ("strict", "teams", "maps") if which == 0 else ("strict",):
            p = predict(z, t, split)
            forecast(d, t, cohort, split, p, rows)
        updates(d, t, z, cohort, rows)
    pd.DataFrame(rows).to_csv(OUT / "feldsparview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
