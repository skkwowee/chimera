"""Price the opportunity to replace exposed teammates in spectator forecasts.

Use all four overlapping development panels. Reconstruct Wake's watch
adjustment at each regular preplant pause. Estimate which teammate
could also challenge the opponent covering a nearby opening, and who
could retain access to the same objective if the lead player drops.
Current roster, geometry, gear and estimated sight are available at
the pause. All learned survival and presence forecasts are previously
held within the same panel. No actual casualty or site state conditions
the forecasts. The joint +15s masses are fixed while winner probabilities
move inside their feasible bounds.

Relay adds three signed contributions to Wake. A threatened position
loses value when a ready ally cannot challenge that same opponent.
Site progress in the last second is compared against incoming aim
toward teammates versus opponents. Progress is credited if a different
living teammate produced a recorded step within 1100 units of a living
opponent in the last two seconds. Discount this credit by exposure to
a ready enemy angle. Use the previous watch exception for in-zone C4
without an active input. Step range tests use the latest emission in
each half-second bin, interpolated opponent positions and no receipt
or audibility claim. The motion and sound windows overlap. Demo-wide
sound availability defines a retrospective scoring subgroup only.

Compare movement and cover with living teammate swaps, older timing,
different opponents and reverse motion. All results are exploratory.
The series intervals condition on the selected forecasts and omit
uncertainty in fitting or choosing the comparisons. These are geometric
opportunities, not evidence of intent, perception or causality.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE, SPLITS, I, J
from larchearly16 import LINK, WIN, joint
from tarnearly16 import compare

SIGN = np.repeat([-1.0, 1.0], 5)
SIDE = np.repeat(np.arange(2), 5)


def load(name, r, *keys):
    with np.load(OUT / f"{name}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        return tuple(f[k] for k in keys)


def steps(r, h, live):
    with np.load(OUT / "demosound-local.npz") as f:
        raw = f["events"][r]
        possible = f["available"][r]
    source = raw[:, :, :, 1]
    assert np.all(source[..., 2][source[..., 0] > 0] == 1100)
    poses = h[r, -9:, :, :3]
    age = source[..., 1] + 32 * np.arange(7, -1, -1)[None, :, None]
    event = (source[..., 0] > 0) & (age > 0) & live[:, None, :]
    # Latest step position per half second, listener interpolated at
    # the event. Limit both positions to present living stakeholders.
    dist = np.zeros_like(age)
    received = np.zeros_like(event)
    valid = live[:, None] & (SIDE[:, None] != SIDE)
    a, t, j = np.where(event)
    for part in range(0, len(a), 50000):
        sl = slice(part, part + 50000)
        u, v, i = a[sl], t[sl], j[sl]
        step = source[u, v, i, 1, None, None] / 32
        loc = step * poses[u, v] + (1 - step) * poses[u, v + 1]
        d = np.linalg.norm(loc - source[u, v, i, None, 3:6], axis=2)
        legal = valid[u, i]
        dist[u, v, i] = np.where(legal, d, np.inf).min(1)
        rows, opponent = np.where(legal & (d <= 1100))
        received[u[rows], v[rows], opponent] = True
    # Position- and movement-matched approximations use endpoints,
    # with no requirement for a step or observable reply.
    segment = poses[:, -5:]
    speed = np.linalg.norm(np.diff(segment, axis=1), axis=3)
    threat = np.zeros_like(speed)
    for j in range(4):
        pos = segment[:, j + 1]
        gap = np.linalg.norm(pos[:, None] - pos[:, :, None], axis=3)
        threat[:, j] = np.where(valid, gap, np.inf).min(2)
    audible = event & (dist <= 1100)

    def any4(x):
        return x[:, -4:].any(1) & live

    return dict(
        available=possible,
        current=any4(audible),
        listener=any4(received),
        short=any4(audible & (age <= 64)),
        prior=any4(audible & (age > 64)),
        older=audible[:, :4].any(1),
        fast=any4(speed > 85),
        move=any4(speed > 55),
        near=any4(threat <= 1100),
        fast_close=any4((speed > 85) & (threat <= 1100)),
        move_close=any4((speed > 55) & (threat <= 1100)),
        emitted=any4(event),
        tight=any4(event & (dist <= 550)),
        wide=any4(event & (dist <= 1650)),
        nonstep=any4(raw[:, :, :, 0, 0] > 0),
        outside=any4(event & (dist > 1100)),
        high=any4(audible & (source[..., 0] >= 2)),
    )


def data():
    d, h = development()[:2]
    with np.load(FILE) as f:
        r = f["r"]
        valid = f["valid"]
    pose = h[r, -5:]
    live = pose[:, -1, :, 5] > 0
    np.testing.assert_array_equal(valid, live[:, I] & live[:, J])
    with np.load(OUT / "pressgrid-local.npz") as f:
        c = f["carrier"][r]
    with np.load(OUT / "pastview-local.npz") as f:
        seen = f["possible"][r, -5:]
        blind = f["flash"][r, -5:] > 0
    gun = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -5:]
    ready = (gun[:, :, :, 0] >= 4) & (gun[:, :, :, 1] > 0) & (gun[:, :, :, 2] == 0) & ~blind
    score = []
    for k in range(5):
        face = np.cos(np.deg2rad(degrees(pose[:, k])))
        score.append((np.exp(38 * (face - 1)) * seen[:, k] * ready[:, k, :, None])[:, I, J] * valid)
    (route,) = load("wakeroute", r, "dist")
    (watch,) = load("umberline", r, "probe")
    cover, lag, wrong = load("valeline", r, "probe", "lag", "wrong")
    (buttons,) = load("quaygrid", r, "x")
    inputs, signal = load("edgeboard", r, "state", "cue")
    with np.load(OUT / "radargrid-local.npz") as f:
        dist = f["dist"][r, :, :, :, 0]
    with np.load(OUT / "oakgrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        focus = f["focus"]
    np.testing.assert_array_equal(inputs[:, :, 16], ready[:, -1, I] * valid)
    near = np.exp(-route[:, :, -1] / 850) * live[:, None]
    stacked = (abs(pose[:, -1, I, 2] - pose[:, -1, J, 2]) > 128) & valid
    tight = inputs[:, :, 0] > np.exp(-650 / 900)
    return dict(
        sounds=steps(r, h, live),
        frame=d.iloc[r].reset_index(drop=True),
        r=r,
        pose=pose,
        live=live,
        c=c,
        ready=ready,
        route=route,
        near=near,
        focus=focus,
        watch=watch,
        score=np.stack(score, 1),
        cover=cover,
        oldcover=lag,
        wrong=wrong,
        buttons=buttons,
        state=inputs,
        signal=signal,
        stacked=stacked,
        close_floor=(tight & stacked).any(1),
        valid=valid,
        dist=dist,
    )


def personal(s, r):
    odds = []
    for k in ("fate", "readout", "open"):
        a, b = load(f"wakesite-{s}-{k}", r, "actor", "fate")
        odds.append(np.stack([0.5 * (a[:, :, 1] + b[:, :, 0]), 0.5 * (a[:, :, 0] + b[:, :, 3]), b[:, :, 4]], 2))
    return np.mean(odds, 0).transpose(2, 0, 1)


def estimate(z, s, ix):
    r = z["r"][ix]
    n = len(r)
    raw, current, drive, threat, disabled, focus = load(
        f"wakeflow-{s}-factors", r, "lost", "current", "drive", "threat", "disabled", "focus"
    )
    np.testing.assert_array_equal(focus, z["focus"][ix])
    active = z["buttons"][ix, :5, 3].any(1)
    inside = (z["buttons"][ix, :, 9] * z["c"][ix]).sum(1) > 0
    np.testing.assert_array_equal(disabled, inside & ~active)
    live = z["live"][ix]
    peer = np.where(live, rotate(live), np.arange(10))
    state = z["state"][ix]
    u = z["watch"][ix]
    sight = z["score"][ix]
    row = np.arange(n)

    def swap(v):
        return v[row[:, None], peer]

    def players(val):
        return val.reshape(n, 10, 5)

    def best(edge):
        return players(edge).max(2)

    def take(edge):
        return np.take_along_axis(players(edge), principal[:, :, None], axis=2)[:, :, 0]

    principal = players(u[:, :, 16]).argmax(2)
    np.testing.assert_allclose(drive, best(u[:, :, 16]))
    np.testing.assert_allclose(threat, current * 0.15 * drive, atol=1e-7)
    death, arrival, other = personal(s, r)
    survive = (1 - death) * live
    pose = z["pose"][ix, -1]
    hp = pose[:, :, 5] / 100
    gear = (pose[:, :, 7] / 5000).clip(0, 1)
    ready = z["ready"][ix, -1] & live
    strength = (0.25 + 0.25 * ready + 0.25 * hp + 0.25 * gear) * live
    danger = 1 - np.exp(-drive)
    protected = (1 - danger) * survive * strength
    access = z["near"][ix]
    here = access[row, focus]
    away = access[row, 1 - focus]
    position = here + 0.5 * away
    expected = arrival + 0.5 * other
    same = (SIDE[:, None] == SIDE) & ~np.eye(10, dtype=bool)

    def backup(val):
        return np.where(same, val[:, None, :], 0).max(2)

    def depth(val):
        return (val - backup(val)).clip(0)

    def coverage(lines):
        # Select the strongest possible opposing shot J on each I.
        # Other friendly K must be able to aim at this same J.
        return players(lines)[row[:, None, None], np.arange(10)[None, None, :], principal[:, :, None]]

    def alternative(lines, ability):
        return (coverage(lines) * same * ability[:, None, :]).max(2)

    central = sight[:, -1]
    static = alternative(central, live)
    mobile = alternative(u[:, :, 15], live)
    prepared = alternative(np.maximum(central, u[:, :, 15]), protected)
    stale = alternative(sight[:, -3], live)
    exchange = peer[:, J] % 5 + 5 * I
    mistake = alternative(np.maximum(central, u[:, :, 15])[row[:, None], exchange], protected)
    full = alternative(np.maximum(central, u[:, :, 15]), live)
    shield = take(z["cover"][ix, :, 11])
    hostile = take(z["cover"][ix, :, 2])
    old_shield = take(z["oldcover"][ix, :, 11])
    wrong_shield = take(z["wrong"][ix, :, 11])
    stack = take(z["stacked"][ix])
    out = {}
    watch = raw + threat
    original = watch.sum(1) * (~disabled)
    out["work"] = original
    out["previous"] = raw.sum(1) * (~disabled)

    # Test reducing exposure costs for a ready replacement, as well
    # as increasing the cost of losing the only effective player.
    def add(name, term, rate=1.0):
        increment = rate * term.sum(1) * (~disabled)
        out[name] = original + increment

    for name, v in dict(
        static=static,
        nearby=mobile,
        cover=full,
        spare=prepared,
        wrong=mistake,
        delay=stale,
        angle=shield,
        lag=old_shield,
        swap=wrong_shield,
        hostile=hostile,
        safe=protected,
        health=hp,
        resource=strength,
        horizon=survive,
        owner=swap(survive),
        arrival=expected,
        alternate=backup(expected),
        reserve=backup(position * protected),
        share=backup(position * protected) / (position + 0.1),
        stack=stack,
    ).items():
        ratio = v.clip(0, 1)
        add("ease_" + name, -threat * ratio)
        add("risk_" + name, threat * ratio)
    # Replace the original exclusive-depth bonus by one using the
    # best available projected replacement instead of a second body.
    cover_revised = (here - backup(here * protected)).clip(0) + 0.5 * (away - backup(away * protected)).clip(0)
    depth0 = depth(here) + 0.5 * depth(away)
    place = position + depth0
    current_presence = SIGN * place
    weakness = cover_revised - depth0
    add("weaker", SIGN * weakness * drive, 0.02)
    add("unique", SIGN * depth0 * drive, 0.02)
    add("presence", current_presence * drive, 0.02)
    add("safe_sign", -SIGN * backup(expected) * drive, 0.02)
    add("danger", SIGN * drive, 0.02)
    add("reserve", SIGN * (position - backup(position * protected)) * drive, 0.02)
    add("relieve", -SIGN * drive * full, 0.02)
    add("contest", SIGN * drive * hostile, 0.02)
    add("match", SIGN * drive * (hostile - full), 0.02)
    add("replace", SIGN * drive * (hostile - shield), 0.02)
    add("helper", SIGN * drive * (hostile - prepared), 0.02)
    add("trapped", SIGN * drive * (1 - full), 0.02)
    add("health", SIGN * drive * hp, 0.02)
    add("preserve", SIGN * drive * expected, 0.02)
    add("risk", SIGN * drive * death, 0.04)
    add("reach", SIGN * drive * (position + weakness), 0.02)

    # A stationary opponent's aim can become relevant even without
    # a site advance. Compare contemporaneous and lagged contact.
    rev = J * 5 + I % 5
    enemy = best(central[:, rev])
    old = best(sight[:, -3, rev])
    lag = best(sight[:, -2, rev])
    ours = best(central)
    clear = best(state[:, :, 10])
    idle = best(u[:, :, 10])
    first = best((u[:, :, 16] - u[:, :, 10]).clip(0))
    back = best((u[:, :, 10] - u[:, :, 16]).clip(0))
    incoming = best(u[:, rev, 15])
    outgoing = best(u[:, :, 15])
    fired = best(z["signal"][ix, :, 1] * u[:, :, 16])
    hurt = best(z["signal"][ix, :, 7] * u[:, :, 16])
    for name, level in dict(
        now=enemy,
        lag=lag,
        old=old,
        novel=enemy - lag,
        recent=enemy - old,
        nearby=drive - enemy,
        visible=clear,
        other=swap(enemy),
        forward=first,
        back=back,
        available=idle,
        gap=drive - incoming,
        cross=drive - outgoing,
        partner=ours,
        incoming=incoming,
        outgoing=outgoing,
        fire=fired,
        injury=hurt,
    ).items():
        add("value_" + name, current_presence * level, 0.025)
        add("pace_" + name, current * level, 0.1)
    add("scale", threat, 1 / 3)
    add("smooth", threat, 0.5)
    add("lower", -threat, 1 / 3)
    # Compare relative site costs across altitude and direction.
    change = z["route"][ix, :, -3] - z["route"][ix, :, -1]
    rawchange = z["dist"][ix, :, -3] - z["dist"][ix, :, -1]
    altered = (np.abs(rawchange) > 335).any(1)
    distance = z["route"][ix, :, -1]
    vertical = np.abs(pose[:, :, 2] - z["pose"][ix, -3, :, 2]) > 56
    direction = change[row, focus]
    add("flat", -threat * vertical)
    add("snap", -threat * altered)
    add("direction", SIGN * drive * np.tanh(direction / 200), 0.025)
    add("project", SIGN * drive * np.exp(-distance[row, focus] / 450), 0.035)

    # A different player may cross the same danger area or move to
    # reinforce a teammate drawing aim. Exclude the mover, preserve
    # all eligible teammates, and test event and location controls.
    def access(t, focus=focus):
        route = z["route"][ix, :, t]
        v = np.exp(-route / 850) * live[:, None]
        area = v[row, focus]
        alt = v[row, 1 - focus]
        return SIGN * (area + depth(area) + 0.5 * (alt + depth(alt)))

    before = access(-3)
    advance = current_presence - before
    prior = before - access(-5)
    peer_access = access(-1, 1 - focus) - access(-3, 1 - focus)
    under = np.stack([best(sight[:, k, rev]) for k in range(5)], 1)
    issued = np.stack([best(sight[:, k]) for k in range(5)], 1)
    danger0 = under[:, -3:].max(1)
    danger1 = under[:, :3].max(1)
    center = under[:, -2:].max(1)
    recent_shots = best(z["signal"][ix, :, 0])
    contact = best(z["signal"][ix, :, 7])
    action = best(z["signal"][ix, :, 4])
    pulse = np.maximum(enemy, lag)
    noise = best(z["signal"][ix, :, 8])
    intent = best(here[:, J] * z["signal"][ix, :, 4])
    distance = np.linalg.norm(pose[:, :, None, :3] - pose[:, None, :, :3], axis=3)
    close = np.exp(-distance / 850)
    low = np.abs(pose[:, :, None, 2] - pose[:, None, :, 2]) < 100
    target = under[:, -3:].max(1)
    adjacent = (same * target[:, None, :] * close).max(2)
    coherent = (same * target[:, None, :] * low).max(2)
    high = (same * target[:, None, :] * ~low).max(2)
    broad = (same * target[:, None, :] * (1 - close)).max(2)
    fresh = backup(target)
    foe = target.reshape(n, 2, 5).max(2)[:, 1 - SIDE]
    for name, x in dict(
        immediate=backup(enemy),
        half=backup(lag),
        prior=backup(old),
        pulse=backup(pulse),
        latest=backup(center),
        long=fresh,
        stale=backup(danger1),
        contact=backup(contact),
        shot=backup(recent_shots),
        noise=backup(noise),
        sight=backup(action),
        zone=backup(intent),
        aim=backup(issued[:, -3:].max(1)),
        both=backup(np.maximum(danger0, issued[:, -3:].max(1))),
        foe=foe,
        self=target,
        live=backup(1 - survive),
        step=backup(drive),
        personal=enemy,
        top=backup(idle),
        near=adjacent,
        far=broad,
        level=coherent,
        above=high,
    ).items():
        add("move_" + name, advance * x, 0.1)
        add("area_" + name, current_presence * x, 0.015)
    add("move_stale_motion", prior * fresh, 0.1)
    add("move_signed", advance * (fresh - foe), 0.1)
    add("move_turn", peer_access * fresh, 0.1)
    add("move_true", advance * backup(target * here), 0.1)
    add("move_arm", advance * fresh * strength, 0.1)
    add("move_quiet", advance * fresh * (1 - target), 0.1)
    add("move_return", advance * fresh * full, 0.1)
    add("move_owner", advance * fresh * survive, 0.1)
    add("move_cycle", advance * swap(enemy), 0.1)
    add("move_swap", swap(advance) * fresh, 0.1)
    add("move_away", advance * (advance * SIGN < 0) * fresh, 0.1)
    add("move_in", advance * (advance * SIGN > 0) * fresh, 0.1)

    # Hold the same area measure while changing which side or actor
    # might hold the angle. Include fair rotation and motion controls.
    def city(name, cost, scale=0.025):
        add("still_" + name, cost, scale)

    for name, term in dict(
        rays=best(u[:, :, 6]),
        own=best(u[:, :, 9]),
        peer=swap(idle),
        current=enemy,
        speed=drive,
        held=idle,
        stale=old,
        helper=shield,
        front=best(u[:, :, 8]),
        visible=clear,
        helper_lag=old_shield,
        move=incoming,
        cross=hostile,
        shift=idle * (1 - shield),
        vertical=idle * stack,
    ).items():
        city(name, current_presence * term)
    city("reserve", SIGN * (position - backup(position * protected)) * idle)
    city("delay", before * idle)
    city("other", access(-1, 1 - focus) * idle)
    city("actor", swap(current_presence) * idle)
    city("crowd", SIGN * position * idle)
    city("depth", SIGN * depth0 * idle)
    city("dual", current_presence * (incoming + idle) * 0.5)
    city("triple", current_presence * (incoming + idle + enemy) / 3)
    city("goods", current_presence * idle * strength)
    city("decline", current_presence * idle * death)
    city("survive", current_presence * idle * survive)
    city("alone", current_presence * idle * (1 - full))
    city("solution", current_presence * idle * (1 - prepared))
    city("help", current_presence * idle * (1 - backup(protected * position).clip(0, 1)))
    city("heavy", current_presence * idle, 0.05)
    city("light", current_presence * idle, 0.0125)

    # Signal 8 indexes a teammate's emitted steps potentially within
    # an opponent's radius. Signal 9 swaps emitter and listener.
    def indicators(m):
        return best(z["signal"][ix, :, m])

    def opposite(v):
        return v.reshape(n, 2, 5).max(2)[:, 1 - SIDE]

    leap = backup(noise)
    heard = indicators(9)
    for name, signal in dict(
        emit=leap,
        listener=backup(heard),
        self=noise,
        actor=heard,
        rival=opposite(noise),
        shot=backup(recent_shots),
        other_shot=opposite(recent_shots),
        seen=backup(action),
        all=live,
        quiet=1 - leap,
        contrast=leap - opposite(noise),
        own=leap - noise,
    ).items():
        add("gain_" + name, -advance * signal, 0.04)
    add("short", -advance * leap, 0.02)
    add("large", -advance * leap, 0.08)
    add("move_alt", -peer_access * leap, 0.04)
    add("move_prior_change", -prior * leap, 0.04)
    add("move_peer", -swap(advance) * leap, 0.04)
    add("move_only", -advance * leap * (advance * SIGN > 0), 0.04)
    add("retreat", -advance * leap * (advance * SIGN < 0), 0.04)
    add("support", -advance * leap * strength, 0.04)
    add("intercept", -advance * leap * (1 - drive), 0.04)
    add("helper_gain", -advance * leap * (1 - target), 0.04)
    add("gain_signal", -advance * leap + advance * (fresh - foe), 0.04)
    add("joint", 0.025 * current_presence * idle * (1 - full) + 0.1 * advance * (fresh - foe))
    add(
        "joint_step",
        0.025 * current_presence * idle * (1 - full) + 0.1 * advance * (fresh - foe) - 0.04 * advance * leap,
    )

    sound = {k: v[ix] for k, v in z["sounds"].items()}
    available = sound.pop("available")
    np.testing.assert_array_equal(noise > 0, sound["current"])
    np.testing.assert_array_equal(heard > 0, sound["listener"])
    lone = current_presence * idle * (1 - full) * 0.025
    team_term = advance * (fresh - foe) * 0.1
    step_term = -advance * leap * 0.04

    def mix(name, pressure=lone, move=team_term, step=step_term, holder=~disabled):
        total = watch + pressure + move + step
        out[name] = total.sum(1) * holder

    # Step controls replace only the signal available at the pause.
    for name, event in sound.items():
        mix("step_" + name, step=-0.04 * advance * backup(event))
    for key, repl in dict(
        solo=noise,
        shot=backup(recent_shots),
        seen=backup(action),
        anywhere=live,
        wrong=backup(swap(noise)),
        opposite=opposite(noise),
        exclusive=leap * (1 - noise),
        response=leap * (1 - drive),
        inward=leap * (advance * SIGN > 0),
        leave=leap * (advance * SIGN < 0),
        body=leap * strength,
    ).items():
        mix("step_" + key, step=-0.04 * advance * repl)
    mix("step_lag", step=-0.04 * prior * leap)
    mix("step_swap", step=-0.04 * swap(advance) * leap)
    mix("step_away", step=-0.04 * peer_access * leap)
    for key, v in dict(
        armed=shield,
        stale=stale,
        wrong=mistake,
        wet=prepared,
        seen=static,
        rotate=swap(full),
        guard=hostile,
        alone=full * 0,
        plain=full * 0 + 1,
    ).items():
        mix("help_" + key, pressure=0.025 * current_presence * idle * (1 - v))
    mix("help_peer", pressure=0.025 * current_presence * swap(idle) * (1 - full))
    mix("help_direct", pressure=0.025 * current_presence * enemy * (1 - full))
    mix("help_angle", pressure=0.025 * current_presence * best(u[:, :, 6]) * (1 - full))
    mix("help_spare", pressure=0.025 * SIGN * (position - backup(position * protected)) * idle)
    mix("help_basis", pressure=0.025 * SIGN * depth0 * idle)
    for k, src in dict(
        old=danger1,
        turn=under[:, -2],
        instant=enemy,
        issued=issued[:, -3:].max(1),
        lag=old,
        incoming=drive,
        peer=swap(target),
        hurt=contact,
    ).items():
        mix("race_" + k, move=0.1 * advance * (backup(src) - opposite(src)))
    mix("race_none", move=0)
    mix("race_actor", move=0.1 * advance * (target - foe))

    mix("race_prior", move=0.1 * prior * (fresh - foe))
    mix("race_swap", move=0.1 * swap(advance) * (fresh - foe))
    mix("race_away", move=0.1 * peer_access * (fresh - foe))
    mix("race_spread", move=0.1 * advance * (fresh + foe))
    mix("larger", step=2 * step_term)
    mix("strong", pressure=lone * 2)
    mix("shorter", step=step_term / 2)
    mix("boost", move=team_term * 2)
    mix("bank", pressure=lone * 0.75, move=team_term * 0.75, step=step_term * 0.75)
    mix("fast", step=0.08 * -advance * leap * (1 - drive))
    mix("active", holder=live.any(1))
    mix("outside", holder=~inside)

    out["cap"] = original + (out["joint_step"] - original).clip(-0.01, 0.01)
    out["limit"] = original + (out["joint_step"] - original).clip(-0.03, 0.03)

    flags = dict(
        disabled=disabled,
        active=active,
        inside=inside,
        cross_floor=z["close_floor"][ix],
        backup=(full * drive > 0.04).any(1),
        exposed=(drive > 0.2).any(1),
        high=(stack & (drive > 0.2)).any(1),
        move=(np.abs(threat) > 0.01).any(1),
        spare=(prepared * drive > 0.04).any(1),
    )

    safe = (1 - drive).clip(0)
    added = -0.08 * advance * safe
    relay = added * leap
    mix("relay", step=relay)
    # The no-step control retains both the direct vulnerability
    # and the movement relative to teammate and enemy incoming aim.
    mix("relay_none", step=0)
    for key, stem in sound.items():
        if key != "current":
            mix("relay_" + key, step=added * backup(stem))
    for key, stem in dict(
        actor=noise,
        cycle=backup(swap(noise)),
        any=live,
        rival=opposite(noise),
        role=leap * strength,
        outward=leap * (advance * SIGN < 0),
        inward=leap * (advance * SIGN > 0),
        alone=leap * (1 - full),
        hit=backup(contact),
        fire=backup(recent_shots),
    ).items():
        mix("relay_" + key, step=added * stem)
    mix("relay_prior_motion", step=-0.08 * prior * safe * leap)
    mix("relay_alt_site", step=-0.08 * peer_access * safe * leap)
    mix("relay_swap", step=-0.08 * swap(advance) * safe * leap)
    mix("relay_swap_risk", step=-0.08 * advance * swap(safe) * leap)
    mix("relay_no_cover", pressure=0.025 * current_presence * idle, step=relay)
    mix("relay_no_access", pressure=0, step=relay)
    mix("relay_geometry", pressure=0.025 * current_presence * best(u[:, :, 6]) * (1 - full), step=relay)
    mix("relay_stale", pressure=0.025 * current_presence * idle * (1 - stale), step=relay)
    mix("relay_swap_enemy", pressure=0.025 * current_presence * idle * (1 - mistake), step=relay)
    mix("relay_empty", move=0, step=relay)
    mix("relay_prior_aim", move=0.1 * advance * (backup(danger1) - opposite(danger1)), step=relay)
    mix("relay_prior_access", move=0.1 * prior * (fresh - foe), step=relay)
    mix("relay_reverse", move=0.1 * advance * (foe - fresh), step=relay)
    mix("relay_asset", pressure=0.025 * SIGN * (position - backup(position * protected)) * idle, step=relay)
    mix("relay_cover", pressure=0.025 * current_presence * idle * (1 - prepared), step=relay)
    mix("relay_full", holder=live.any(1), step=relay)
    mix("relay_half", step=relay * 0.5)
    mix("relay_late", holder=~inside, step=relay)
    mix("relay_height", pressure=lone * (~stack), step=relay)
    mix("relay_level", pressure=lone * (~stack), move=team_term * (~stack), step=relay * (~stack))
    mix("relay_flat", step=-0.08 * advance * leap)
    out["relay_ground"] = np.where(z["close_floor"][ix], original, out["relay"])
    out["relay_nuke"] = np.where(z["frame"]["map"].to_numpy()[ix] == "nuke", original, out["relay"])
    out["relay_cap"] = original + (out["relay"] - original).clip(-0.01, 0.01)
    out["relay_limit"] = original + (out["relay"] - original).clip(-0.03, 0.03)
    np.testing.assert_allclose(
        out["relay"], ((watch + lone + team_term + relay) * (~disabled[:, None])).sum(1), atol=1e-7
    )
    np.savez(
        OUT / f"yarnflow-{s}-factors-local.npz",
        r=r,
        disabled=disabled,
        watch=watch,
        lone=lone,
        team=team_term,
        step=step_term,
        relay=relay,
        advance=advance,
        emit=noise,
        listener=heard,
        eligible=leap,
        drive=drive,
        focus=focus,
        backup=full,
        friend=fresh,
        opposition=foe,
    )
    flags.update(
        available=available,
        steps=sound["current"].any(1),
        heavy=(abs(relay) > 0.01).any(1),
        run=(sound["fast_close"]).any(1),
        late=z["frame"].seconds.to_numpy()[ix] >= 75,
        nuke=z["frame"]["map"].to_numpy()[ix] == "nuke",
        absent=~available,
    )

    return out, flags


def score(z, s, rows):
    with np.load(FILE) as f:
        ix = np.flatnonzero(f[s + "_test"].any(0))
        np.testing.assert_array_equal(z["r"], f["r"])
    r = z["r"][ix]
    frame = z["frame"].iloc[ix].reset_index(drop=True)
    y = frame.win.to_numpy()
    delta, flags = estimate(z, s, ix)
    for policy in ("clock", "review"):
        (base,) = load(f"umberjoint-{s}-{policy}", r, "blend")
        (ref,) = load(f"wakeflow-{s}-{policy}", r, "watch")
        prior = base @ WIN
        flow = base @ LINK
        estimates = {k: (prior + change).clip(flow[:, 3], 1 - flow[:, 2]) for k, change in delta.items()}
        np.testing.assert_allclose(estimates.pop("work"), ref @ WIN, atol=2e-7)
        estimates["watch"] = ref @ WIN
        estimates["base"] = prior
        bank = {k: dict(win=(v - y) ** 2) for k, v in estimates.items()}
        tests = [("watch", k) for k in estimates if k != "watch"]
        tests.extend([(k, "relay") for k in estimates if k.startswith("relay_")])
        tests.extend([(k, "relay") for k in ("joint", "joint_step", "larger", "fast", "base", "previous")])
        tests.extend(
            [
                (k, "joint_step")
                for k in (
                    "step_older",
                    "step_emitted",
                    "step_fast_close",
                    "step_listener",
                    "step_wrong",
                    "step_prior",
                    "step_solo",
                    "joint",
                    "race_none",
                    "help_plain",
                    "help_alone",
                )
            ]
        )
        compare(rows, s, policy, "all", frame, bank, tests, r >= 0)
        picks = (
            "joint_step",
            "relay",
            "relay_none",
            "relay_empty",
            "relay_no_access",
            "relay_flat",
            "relay_fast_close",
            "relay_prior",
            "relay_emitted",
            "relay_older",
            "relay_actor",
            "relay_cap",
            "relay_geometry",
            "relay_full",
            "relay_limit",
            "relay_asset",
            "relay_inward",
            "relay_cover",
            "relay_listener",
            "relay_ground",
            "relay_short",
            "joint",
        )
        cond = base[:, [1, 3]] / flow[:, :2].clip(1e-10)
        selected = {k: joint(flow, cond, estimates[k]) for k in picks}
        np.savez(OUT / f"yarnflow-{s}-{policy}-local.npz", r=r, **selected)
        flags.update(ground=~flags["cross_floor"], other_maps=~flags["nuke"], quiet=~flags["steps"])
        for label, mask in flags.items():
            if mask.sum() < 20:
                continue
            pairs = [("watch", k) for k in ("relay", "joint_step", "relay_inward", "relay_none", "relay_full")]
            pairs += [
                (k, "relay")
                for k in (
                    "relay_none",
                    "relay_older",
                    "relay_fast_close",
                    "relay_actor",
                    "relay_listener",
                    "relay_empty",
                    "relay_no_access",
                    "relay_full",
                )
            ]
            compare(rows, s, policy, label, frame, bank, pairs, mask)
    print(s, flush=True)


def main():
    z = data()
    rows = []
    for s in SPLITS:
        score(z, s, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "yarnflow.csv", index=False, float_format="%.10f")
    tab = df.query("scope=='all' and ref=='watch'").pivot(columns=["split", "policy"], index="model", values="gain")
    tab["avg"] = tab.mean(axis=1)
    print((1e6 * tab.sort_values("avg", ascending=False).head(20)).round(1).to_string())


if __name__ == "__main__":
    main()
