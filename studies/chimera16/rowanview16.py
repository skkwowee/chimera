"""The first post-kill landmark from the surviving shooter's perspective.

Cedar's 7,896 overlapping development episodes. A fresh injury to j,
an opposing firearm kill of j within 0..55 ticks, then first strictly
later 8-tick landmark. Shooter i and at least one opponent remain alive,
round continuing. Require sampled roster and pose checks. Trade flags
j killing a teammate of i by firearm in the preceding 128 ticks, using
the public kill feed. No later engagement required.

Horizon +1..128 ticks or round end. Hit is incoming opposing firearm HP.
Late and Second require first incoming damage after 32 and 64 ticks.
Deal is own opposing gun HP dealt. Back requires dying to a living
opposing firearm user, Lost any death. Recover is Hit and no death.
Answer and Support require later opposing firearm HP dealt to the
unique first attacker, by i or a teammate respectively, the latter
before i dies. Fire delay is first personal gun discharge, including
possible continuation. Missing delays use 999. Ties in damage source
are retained but cannot count as a targeted reply.

Use friendly information and estimated potential contacts. Sight checks
field of view, scope, map geometry, smoke proxies and flash field. Basic
uses friendly state and firing. Move adds orientation change and speed.
Spacing adds friendly geometry and last personally visible victim range.
Sight adds current and previous potential contacts. Wall adds static
visibility around the player, including forward and reverse extrapolation.
Gun adds reported firearm activity. Squad adds friendly cue summaries.
No hidden enemy location, direction or identity enters these predictors.

Unmatched pulses use reported player_sound step messages at 700 (Close),
1100 (Steps) or 1500 units (Wide), or gun reports at 2000. Interpolate
positions only through forecast. Ignore own emissions and discard bins
with in-range friendly emitters. No message means zero. Post uses only
the part of the latest eight ticks after the kill, Pre the remainder.
Full adds personal recent steps at two radii. History shifts back and
Other uses nearest living teammate with self fallback. Actual hearing,
attention, intention and causation cannot be established.

All ridge fits exclude both teams, event and map. Positive Brier gains
favor model over reference. Phase multiplies no-early-hit probability by
later risk, or hit probability by risk conditional on being hit. Only
training data filtered for second stage. Conditional calibration reports
held hit cases with predicted hit >.05, not deployment performance.
Alerts select first threshold crossing per round then highest estimate.
A counts hits, B mean probability, gain observed minus predicted, Lead
median seconds on hits. Half and Second count hits beyond 32 and 64 ticks
respectively. Phase_alert Half instead counts too-early injuries. Budget
takes retrospective unlabeled score thresholds with equal volume, pairs
differences over union of rounds. Exploratory pointwise series intervals
hold forecasts, matching and cutoffs fixed.

Source, Observer and Response are separate retrospective audits only.
Source checks whether a step emitter was responsible and estimates static
occlusion at emission. Observer matches on hidden nearest rival range,
available sight, map and smoke obstruction, density and other stated
controls, greedy distinct pairs in different rounds, maximum range
difference 150 units. Motion adds movement, Tight also map and side.
Response requires hidden rivals, nearest within 750 units and age<=48.
Match on movement, bearing, spacing, earlier turns and state with range
difference <=140. Turn is living 16 ticks later and gaining >=10 degrees
toward the frozen nearest rival direction. Mirror reflects about gaze,
Advance/Retreat require >20 units of displacement along that bearing.
These audits do not feed forecasts or player caches. A and B in contrasts
are group means, gain A minus B. Win residual subtracts held Full.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from arborview16 import contrast
from bayview16 import fit
from cedarview16 import closest, cues, first, run
from history16 import OUT
from refugegrid16 import read
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import angle, eye, gaze, torso, unit


def base():
    d, z, ev, fall, killer, gun, t, _, _, x, vis = run()
    shots, heard, fire, hit = cues(z, t, ev)
    r, j, clock, death = t["r"], t["j"], t["clock"], t["death"]
    i = killer[r, j]
    a = np.arange(len(r))
    assert (fall[r, i] > clock).all()
    assert (x[a, 2, i, 5] > 0).all()
    side = i[:, None] // 5 == np.arange(10) // 5
    living = x[:, 2, :, 5] > 0
    friendly = side & living
    others = friendly & (np.arange(10) != i[:, None])
    dist = np.linalg.norm(x[:, 2, :, :3] - x[a, 2, None, i, :3], axis=2)
    gap = np.where(others, dist, 9999)
    nearest = np.where(others.any(1), gap.argmin(1), i)
    # Public kill feed only. Was a teammate killed by j in the last two
    # seconds before the event? The current weapon kill is established.
    recent = death[:, None] - fall[r]
    trade = ((killer[r] == j[:, None]) & side & (recent > 0) & (recent <= 128) & gun[r]).any(1)
    t.update(i=i, allies=friendly.sum(1), foes=(living & ~side).sum(1), trade=trade, nearest=nearest, gap=gap.min(1))
    t.update(steps=heard[a, i, 0, 0], loud=heard[a, i, 1, 0], shots=shots[a, i, 0])
    return d, z, ev, fall, killer, gun, t, x, vis, shots, heard, fire[a, i], hit[a, i], others, dist


def labels(d, z, ev, fall, killer, gun, t, fire, outgoing):
    r, i, clock, death, e = (t[k] for k in ("r", "i", "clock", "death", "e"))
    when = fall[r, i]
    by = killer[r, i]
    lag = when - clock
    assert (lag > 0).all()
    lost = lag <= 128
    back = lost & (by >= 0) & (by // 5 != i // 5) & gun[r, i] & (fall[r, by] > when)
    # Exact Cedar clock check. Original endpoint includes fewer than
    # 128 future ticks after the new decision.
    with np.load(OUT / "cedarview-local.npz") as old:
        k = np.searchsorted(e, old["e"])
        np.testing.assert_array_equal(np.bincount(k, weights=old["trade"]), back & (when <= death + 128))
    # Does anyone hit the first damaging opponent in reply?
    hurt = ev[
        (ev[:, 5] == 0)
        & (ev[:, 4] == 1)
        & (ev[:, 6] > 0)
        & (ev[:, 2] >= 0)
        & (ev[:, 3] >= 0)
        & (ev[:, 2] // 5 != ev[:, 3] // 5)
    ]
    incoming = np.full(len(r), 999)
    source = np.full(len(r), -1)
    relief = np.full(len(r), 999)
    self_reply = relief.copy()
    helper = relief.copy()
    ties = np.zeros(len(r), bool)
    lo, hi = np.searchsorted(hurt[:, 0], [r, r + 1])
    for k, (l, h) in enumerate(zip(lo, hi, strict=True)):
        dt = hurt[l:h, 1] - clock[k]
        who, victim = hurt[l:h, 2:4].T
        future = (dt > 0) & (dt <= 128)
        mask = future & (victim == i[k])
        allies = (who // 5 == i[k] // 5) & (who != i[k])
        helper[k] = dt[allies & future].min(initial=999)
        if not mask.any():
            continue
        incoming[k] = dt[mask].min()
        targets = np.unique(who[mask & (dt == incoming[k])])
        if len(targets) != 1:
            ties[k] = True
            continue
        source[k] = targets[0]
        respond = future & (dt > incoming[k]) & (victim == source[k])
        relief[k] = dt[respond & allies].min(initial=999)
        self_reply[k] = dt[respond & (who == i[k])].min(initial=999)
    got = incoming <= 128
    y = dict(
        hit=got,
        back=back,
        lost=lost,
        late=got & (incoming > 32),
        deal=outgoing <= 128,
        win=d.win.to_numpy()[r] == (i < 5),
        early=got & (incoming <= 32),
        second=got & (incoming > 64),
        exposed=got & (incoming < outgoing),
        ahead=(outgoing < incoming) & (outgoing <= 128),
        answer=self_reply <= 128,
        support=(relief <= 128) & (relief < lag),
        ally=helper <= 128,
        recover=got & ~lost,
        first_back=back & (lag > 32),
    )
    delays = dict(
        incoming=incoming,
        exit=np.where(lost, lag, 999),
        outgoing=outgoing,
        fire=fire,
        reply=self_reply,
        relief=relief,
        helper=helper,
        tie=ties,
        full=z["remaining"][e] >= t["age"] + 128,
    )
    return y, delays, source, by


def sounds(z, t, ev, x, heard):
    # Reconstruct step pulses. Each emitter location gets discarded
    # after applying the range mask. Do not feed a source identity,
    # distance or unobserved direction to any model.
    log = ev[(ev[:, 2] >= 0) & (ev[:, 5] == 3)]
    r, i, j, age, clock, e = (t[k] for k in ("r", "i", "j", "age", "clock", "e"))
    a = np.arange(len(i))
    s, h = np.searchsorted(log[:, 0], [r, r + 1])
    n = h - s
    u = np.repeat(a, n)
    record = log[np.repeat(s - n.cumsum() + n, n) + np.arange(len(u))]
    lag = clock[u] - record[:, 1]
    valid = (lag >= 0) & (lag < 24)
    u, src, lag = u[valid], record[valid, 2], lag[valid]
    dt = age[u] - lag
    hi = z["off"].searchsorted(dt)
    lo = hi - 1
    assert (z["off"][hi] <= age[u]).all()
    ratio = (dt - z["off"][lo]) / (z["off"][hi] - z["off"][lo])

    def point(w):
        return (1 - ratio[:, None]) * z["x"][e[u], lo, w, :3] + ratio[:, None] * z["x"][e[u], hi, w, :3]

    position = point(src)

    def count(mask):
        return np.bincount(u[mask], minlength=len(r))

    friendly = src // 5 == i[u] // 5
    offset = clock[u] - lag - t["death"][u]

    def detect(observer):
        within = src != observer[u]
        dist = np.linalg.norm(point(observer[u]) - position, axis=1)

        def flag(radius, mask):
            valid = within & mask & (dist <= radius)
            return (count(valid) > 0) & (count(valid & friendly) == 0)

        return dict(
            close=flag(700, lag < 8),
            steps=flag(1100, lag < 8),
            wide=flag(1500, lag < 8),
            prior=flag(700, (lag >= 8) & (lag < 16)),
            older=flag(700, lag >= 16),
            past=flag(1100, (lag >= 8) & (lag < 16)),
            old=flag(1100, lag >= 16),
            post=flag(700, (lag < 8) & (offset > 0)),
            pre=flag(700, (lag < 8) & (offset <= 0)),
            any_close=flag(700, lag < 24),
        ), dist

    obs, dist = detect(i)
    alternate, _ = detect(t["nearest"])
    np.testing.assert_array_equal(t["steps"], obs["steps"])
    np.testing.assert_array_equal(heard[a, i, 0, 1], obs["past"])
    np.testing.assert_array_equal(heard[a, t["nearest"], 0, 0], alternate["steps"])
    t.update(obs, peer=alternate["close"], step_peer=alternate["steps"], own_step=count((src == i[u]) & (lag < 8)) > 0)
    # Retain hidden info here for the later source audit only.
    return u, src, lag, dist, position, point(i[u])


def post_shots(z, t, ev):
    log = ev[(ev[:, 2] >= 0) & (ev[:, 5] == 2) & (ev[:, 4] == 1)]
    r, i = t["r"], t["i"]
    lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
    count = hi - lo
    u = np.repeat(np.arange(len(r)), count)
    records = log[np.repeat(lo - count.cumsum() + count, count) + np.arange(len(u))]
    live = (records[:, 1] > t["death"][u]) & (records[:, 1] <= t["clock"][u]) & (records[:, 2] != i[u])
    u = u[live]
    src = records[live, 2]
    dt = records[live, 1] - t["tick"][u]
    h = z["off"].searchsorted(dt)
    f = (dt - z["off"][h - 1]) / (z["off"][h] - z["off"][h - 1])

    def pos(slot):
        return (1 - f[:, None]) * z["x"][t["e"][u], h - 1, slot, :3] + f[:, None] * z["x"][t["e"][u], h, slot, :3]

    close = np.linalg.norm(pos(src) - pos(i[u]), axis=1) <= 2000
    same = src // 5 == i[u] // 5
    t["post_loud"] = (np.bincount(u[close], minlength=len(r)) > 0) & (
        np.bincount(u[close & same], minlength=len(r)) == 0
    )


def barriers(d, t, x, sound):
    # Fixed circular probes at two distances over a flat path around
    # the player's current facing. No enemy location required.
    path = OUT / "rowanview-rays-local.npz"
    if path.exists():
        with np.load(path) as q:
            np.testing.assert_array_equal(q["e"], t["e"])
            return q["field"], q["lines"], q["unblocked"]
    u, src, age, distance, position, listener = sound
    n = len(t["r"])
    i = t["i"]
    a = np.arange(n)
    p = x[a, 2, i]
    current = eye(p)
    delta = current - eye(x[a, 1, i])
    delta[:, 2] = 0
    theta = np.arange(16) * np.pi / 8 + np.deg2rad(p[:, 3, None])
    directions = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=-1)
    field = np.zeros((n, 3, 16, 4), bool)
    lines = np.zeros((n, 10), bool)
    unblocked = np.zeros(len(u), bool)
    maps = d["map"].to_numpy()[t["r"]]
    for name in np.unique(maps):
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        k = np.flatnonzero(maps == name)
        for h, step in enumerate((0, 2, -2)):
            loc = current[k] + step * delta[k]
            origin = np.repeat(loc, 16, axis=0)
            for j, radius in enumerate((125, 350, 700, 1100)):
                target = origin + directions[k].reshape(-1, 3) * radius
                field[k, h, :, j] = clear(scene, origin, target).reshape(len(k), 16)
        f = np.arange(10)
        row, slot = np.where((x[k, 2, :, 5] > 0) & (f // 5 == i[k, None] // 5) & (f != i[k, None]))
        b = k[row]
        lines[b, slot] = clear(scene, current[b], torso(x[b, 2, slot]))
        # Observer audit only. Distinguish approximate direct and
        # obstructed paths for already recorded messages.
        use = np.flatnonzero((maps[u] == name) & (distance <= 1500) & (src // 5 != i[u] // 5))
        unblocked[use] = clear(scene, listener[use] + [0, 0, 60], position[use] + [0, 0, 42])
        del mesh, scene, tri
    np.savez_compressed(path, e=t["e"], field=field, lines=lines, unblocked=unblocked)
    return field, lines, unblocked


def design(d, z, ev, t, x, v, shots, heard, others, dist, sound):
    post_shots(z, t, ev)
    n = len(t["r"])
    a = np.arange(n)
    i, j = t["i"], t["j"]
    p = x[a, 2, i]
    prev = x[a, 1, i]
    old = x[a, 0, i]
    friend = t["nearest"]
    field, lines, unblocked = barriers(d, t, x, sound)
    t["open"] = field[:, 0, :, 2].mean(1)
    t["lines"] = lines.sum(1)

    def speed(last, at):
        return np.linalg.norm(at[:, :2] - last[:, :2], axis=1) * 8

    rotation = angle(gaze(prev), gaze(p))
    t.update(
        hp=p[:, 5],
        ready=(p[:, 8] > 0) & (p[:, 9] == 0) & (p[:, 14] <= 0),
        speed=speed(prev, p),
        turn=rotation,
        seen=v[a, 2, i].any(1),
        flash=p[:, 14] > 0,
        marker=eye(p),
        nearest_clear=lines[a, friend],
    )
    # j's final position is not assumed known. Gate it on prior
    # personal potential sight before deriving distance or angles.
    prior = v[a, 3, i, j]
    dist_j = np.zeros(n)
    error = np.zeros(n)
    moved = np.zeros(n)
    g = a[prior]
    anchor = torso(x[g, 3, j[g]])
    dist_j[g] = np.linalg.norm(anchor - eye(p[g]), axis=1)
    error[g] = angle(gaze(p[g]), anchor - eye(p[g]))
    moved[g] = np.linalg.norm(anchor - eye(prev[g]), axis=1) - dist_j[g]
    t.update(last_seen=prior, last_range=dist_j)
    count = t["allies"]
    peers = others
    played = shots.sum(2)
    ally_shots = (played * peers).sum(1)
    health = (x[:, 2, :, 5] * peers).sum(1) / 100
    value = (x[:, 2, :, 7] * peers).sum(1) / 5000
    w = (t["clock"] - t["death"]) / 8
    basic = np.c_[
        np.ones(n),
        i < 5,
        count,
        t["foes"],
        count - t["foes"],
        count == 1,
        t["foes"] == 1,
        p[:, 13],
        t["age"] / 64,
        w,
        t["trade"],
        (t["clock"] - z["start"][t["e"]]) / 6400,
        p[:, 5:8] / [100, 100, 5000],
        p[:, 8].clip(max=30) / 30,
        p[:, 9:12],
        t["ready"],
        t["flash"],
        prev[:, 5] > p[:, 5],
        old[:, 5] > prev[:, 5],
        health,
        value,
        ally_shots,
        shots[a, i],
        shots[a, i, 0] > 0,
        t["own_step"],
    ]
    move = np.c_[
        rotation / 60,
        angle(gaze(old), gaze(prev)) / 60,
        rotation > 15,
        t["speed"] / 250,
        speed(old, prev) / 250,
        t["speed"] < 30,
        t["speed"] > 175,
        (p[:, 2] - prev[:, 2]) / 32,
        ((p[:, :3] - prev[:, :3]) * gaze(p)).sum(1) / 32,
    ]
    draw = np.exp(-dist / 600) * peers
    density = np.c_[
        np.minimum(t["gap"], 2000) / 1000,
        draw.max(1),
        draw.sum(1),
        lines.sum(1),
        t["nearest_clear"],
        (draw * lines).max(1),
        ((dist < 400) & peers).sum(1),
        ((dist < 1100) & peers).sum(1),
        ((played > 0) & peers).sum(1),
    ]
    prior_state = np.c_[
        prior, dist_j / 1200, error / 120, moved / 32, (dist_j < 500) & prior, prior * np.exp(-dist_j / 500)
    ]

    def geometry(k):
        mask = v[a, k, i].copy()
        mask[a, j] = False
        chosen, target, attrs = closest(x[:, k], mask, i)
        return np.c_[attrs, chosen >= 0]

    view = np.c_[geometry(2), geometry(1), geometry(0), t["seen"] * t["ready"], v[a, 2, friend].any(1) & (i != friend)]

    def probe(q):
        return np.c_[q.mean(1), q[:, [15, 0, 1]].mean(1), q[:, 6:11].mean(1), q[:, :, 2].sum(1) < 3]

    walls = np.c_[probe(field[:, 0]), field[:, 1].mean(1), field[:, 2].mean(1)]
    self_sound = heard[a, i]
    other_sound = heard[a, friend]

    def audio(f):
        return np.c_[f, f * t["seen"], f * t["ready"], f * t["open"], f * (t["speed"] > 120)]

    gun = np.c_[audio(t["loud"]), audio(t["post_loud"]), self_sound[:, 1, 1:]]
    team = np.c_[
        (heard[:, :, :, 0] * peers[:, :, None]).sum(1),
        other_sound[:, 1, 0],
        (heard[:, :, :, 1] * peers[:, :, None]).sum(1),
    ]
    forms = {"basic": np.arange(basic.shape[1])}
    mats = [basic]

    def add(key, parent, h):
        start = sum(q.shape[1] for q in mats)
        forms[key] = np.r_[forms[parent], start : start + h.shape[1]]
        mats.append(h)

    add("move", "basic", move)
    add("spacing", "move", np.c_[density, prior_state])
    add("sight", "spacing", view)
    add("wall", "sight", walls)
    add("gun", "wall", gun)
    add("squad", "gun", team)
    add("sound", "squad", np.c_[audio(t["steps"]), self_sound[:, 0, 1:]])
    for key in ("close", "steps", "prior", "older", "peer", "wide", "post", "pre", "past", "step_peer"):
        add(key, "squad", audio(t[key]))
    add("full", "squad", np.c_[audio(t["close"]), audio(t["steps"]), t["prior"], t["older"], t["post"], t["pre"]])
    add("history", "squad", np.c_[audio(t["prior"]), audio(t["past"]), t["older"], t["old"]])
    add("other", "squad", np.c_[audio(t["peer"]), audio(t["step_peer"]), other_sound[:, 0, 1:]])
    return np.column_stack(mats), forms, unblocked


def solve(rows):
    d, z, ev, fall, killer, gun, t, x, v, shots, heard, fire, outgoing, others, dist = base()
    raw = sounds(z, t, ev, x, heard)
    y, delay, src, by = labels(d, z, ev, fall, killer, gun, t, fire, outgoing)
    mat, forms, unblocked = design(d, z, ev, t, x, v, shots, heard, others, dist, raw)
    assert np.isfinite(mat).all()
    predictions = fit(d, t["r"], mat, np.column_stack(list(y.values())), forms)
    p = {label: dict(zip(y, values.T, strict=True)) for label, values in predictions.items()}
    assert np.all(~y["back"] | y["hit"])
    staged = phases(d, t, y, mat, forms, p, rows)
    archive = dict(**t, **y, **delay)
    archive.update({"phase_" + key: v for key, v in staged["full"].items()})
    archive["phase_base_back"] = staged["squad"]["back"]
    for key, model in [
        ("p", "full"),
        ("base", "squad"),
        ("wall", "wall"),
        ("short", "close"),
        ("prior", "history"),
        ("peer", "other"),
    ]:
        archive.update({key + "_" + label: v for label, v in p[model].items()})
    np.savez_compressed(OUT / "rowanview-write-local.npz", **archive)
    (OUT / "rowanview-write-local.npz").replace(OUT / "rowanview-local.npz")
    return d, t, y, delay, p, raw, src, by, unblocked, mat, forms


def scores(d, t, y, p, rows):
    checks = [
        ("move", "basic"),
        ("spacing", "move"),
        ("sight", "spacing"),
        ("wall", "sight"),
        ("gun", "wall"),
        ("squad", "gun"),
        ("full", "squad"),
        ("full", "history"),
        ("full", "other"),
        ("history", "squad"),
        ("close", "squad"),
        ("steps", "squad"),
        ("close", "prior"),
        ("close", "peer"),
        ("steps", "step_peer"),
        ("post", "squad"),
        ("post", "pre"),
        ("full", "basic"),
    ]
    r = t["r"]
    k = first(r, t["clock"], t["i"])
    once = np.zeros(len(r), bool)
    once[k] = True
    for scope, mask in dict(
        all=r >= 0, round=once, trade=t["trade"], blind=~t["seen"], silent=~t["seen"] & ~t["loud"], peer=t["allies"] > 1
    ).items():
        ix = np.flatnonzero(mask)
        boot = bootstrap(d, r[ix])
        for model, ref in checks:
            if scope != "all" and model not in ("full", "close"):
                continue
            for name in ("hit", "late", "back", "win", "deal", "exposed", "support"):
                if scope != "all" and name not in ("hit", "late", "back"):
                    continue
                v = y[name][ix]
                a = (p[model][name][ix] - v) ** 2
                b = (p[ref][name][ix] - v) ** 2
                rows.append(
                    dict(
                        test="score",
                        scope=scope,
                        model=model,
                        ref=ref,
                        label=name,
                        n=len(ix),
                        rate=v.mean(),
                        a=a.mean(),
                        b=b.mean(),
                        **boot(b - a),
                    )
                )


def alerts(d, t, y, m, p, rows):
    for name, cuts in dict(hit=(0.35, 0.5, 0.65), late=(0.2, 0.3), back=(0.25, 0.4)).items():
        for model in ("squad", "history", "full"):
            estimate = p[model][name]
            for cut in cuts:
                q = np.flatnonzero(estimate >= cut)
                if not len(q):
                    continue
                ix = q[first(t["r"][q], t["clock"][q], estimate[q])]
                if len(ix) < 10:
                    continue
                boot = bootstrap(d, t["r"][ix])
                v = y[name][ix]
                lag = m["exit" if name == "back" else "incoming"][ix][v]
                rows.append(
                    dict(
                        test="alert",
                        scope=str(cut),
                        model=model,
                        label=name,
                        n=len(ix),
                        rate=v.mean(),
                        a=v.sum(),
                        b=estimate[ix].mean(),
                        lead=np.median(lag) / 64 if len(lag) else np.nan,
                        half=(lag > 32).sum(),
                        second=(lag > 64).sum(),
                        no_shot=(m["fire"][ix][v] > 32).sum(),
                        **boot(v - estimate[ix]),
                    )
                )
    for budget in (300, 600):
        for name in ("hit", "late", "back"):

            def choose(model, name=name, budget=budget):
                estimate = p[model][name]
                peak = np.zeros(len(d))
                np.maximum.at(peak, t["r"], estimate)
                q = np.flatnonzero(estimate >= np.sort(peak)[-budget])
                k = q[first(t["r"][q], t["clock"][q], estimate[q])]
                assert len(k) == budget
                return k

            for ref in ("squad", "history"):
                a, b = choose("full"), choose(ref)
                both = np.union1d(t["r"][a], t["r"][b])
                boot = bootstrap(d, both)
                for outcome in [name, "late", "second"] if name == "hit" else [name]:
                    va, vb = [np.bincount(t["r"][k], weights=y[outcome][k], minlength=len(d))[both] for k in (a, b)]
                    rows.append(
                        dict(
                            test="budget",
                            model=name,
                            scope=str(budget),
                            ref=ref,
                            label=outcome,
                            n=budget,
                            a=va.sum(),
                            b=vb.sum(),
                            **boot((va - vb) * len(both) / budget),
                        )
                    )


def audit(d, t, y, m, p, raw, src, by, unblocked, rows):
    u, source, age, dist, _, _ = raw
    r = t["r"]

    # Observer attribution of the physical source. No IDs are exported.
    def has(mask):
        return np.bincount(u[mask], minlength=len(r)) > 0

    for label, radius in [("close", 700), ("steps", 1100), ("post", 700)]:
        exposed = t[label]
        usable = (age < 8) & (dist <= radius) & (source != t["i"][u])
        if label == "post":
            usable &= age < (t["clock"] - t["death"])[u]
        direct = has(usable & unblocked)
        enemy = has(usable & (source != t["j"][u]))
        dead = has(usable & (source == t["j"][u]))
        actual = has(usable & (source == src[u]))
        returned = has(usable & (source == by[u]))
        for scope, filter0 in [("pulse", r >= 0), ("hit", y["hit"]), ("back", y["back"]), ("late", y["late"])]:
            k = np.flatnonzero(exposed & filter0)
            boot = bootstrap(d, r[k])
            for key, flag in dict(
                extra=enemy,
                fallen=dead,
                only_fallen=~enemy,
                clear=direct,
                hit_source=actual,
                return_source=returned & y["back"],
            ).items():
                value = flag[k]
                rows.append(
                    dict(
                        test="source",
                        model=label,
                        scope=scope,
                        label=key,
                        n=len(k),
                        a=value.sum(),
                        rate=value.mean(),
                        **boot(value.astype(float)),
                    )
                )
        for scope, subset in [
            ("all", r >= 0),
            ("hidden", ~t["seen"]),
            ("masked", ~t["seen"] & ~t["loud"]),
            ("indirect", ~(exposed & direct)),
            ("alive_source", ~(exposed & dead)),
            ("trade", t["trade"]),
            ("long", m["full"]),
        ]:
            k = np.flatnonzero(subset)
            if min(exposed[k].sum(), (~exposed[k]).sum()) < 10:
                continue
            est = contrast(d, r[k], exposed[k])
            for key, flag in dict(
                hit=y["hit"],
                late=y["late"],
                back=y["back"],
                deal=y["deal"],
                win=y["win"],
                residual=y["hit"] - p["squad"]["hit"],
            ).items():
                rows.append(dict(test="association", model=label, scope=scope, label=key, **est(flag[k])))


def observer(d, t, y, p, rows):
    # Retrospective matching on otherwise hidden enemy positions tests
    # confounding only. No forecast or player cache uses these values.
    from recoverfield16 import rays
    from scipy.spatial import cKDTree

    z = read()
    r = t["r"]
    e, i = t["e"], t["i"]
    a = np.arange(len(e))
    x = z["x"][e, z["off"].searchsorted(t["age"])]
    pre = z["x"][e, z["off"].searchsorted(t["age"] - 8)]
    path = OUT / "rowanview-check-local.npz"
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(f["e"], e)
            clear_now = f["check"]
    else:
        wall, smoke = rays(d.iloc[r].reset_index(drop=True), x, (t["clock"] - z["start"][e]) / 64)
        clear_now = (wall & ~smoke)[a, i]
        np.savez_compressed(path, e=e, check=clear_now)
    enemy = (x[:, :, 5] > 0) & (np.arange(10) // 5 != i[:, None] // 5)
    assert enemy.any(1).all()
    gap = np.where(enemy, np.linalg.norm(x[:, :, :3] - x[a, i, None, :3], axis=2), np.inf)
    j = gap.argmin(1)
    nearest = gap[a, j]
    before = np.linalg.norm(pre[a, j, :3] - pre[a, i, :3], axis=1)
    distance_change = before - nearest
    speed = np.linalg.norm(x[a, j, :2] - pre[a, j, :2], axis=1) * 8
    line = clear_now[a, j]
    clear_other = (clear_now & enemy).any(1)
    density = (gap < 700).sum(1)
    arena = pd.factorize(d["map"].to_numpy()[r])[0]
    team = t["i"] < 5
    direct = np.c_[
        nearest.clip(max=2000) / 220,
        density * 0.75,
        (gap < 1100).sum(1) * 0.5,
        t["open"] * 2,
        t["allies"] / 3,
        t["foes"] / 3,
    ]
    personal = np.c_[
        t["hp"] / 90,
        t["gap"].clip(max=1200) / 1200,
        t["speed"] / 220,
        t["loud"] * 0.75,
        t["trade"] * 0.65,
        t["ready"] * 0.5,
    ]
    motion = np.c_[distance_change / 30, speed / 160]
    constrained = np.c_[10 * t["seen"], 10 * line, 10 * clear_other]
    for key in ("close", "post", "steps"):
        observed = t[key]
        for scope, mask, extra in [
            ("range", r >= 0, np.c_[direct, constrained]),
            ("map", r >= 0, np.c_[direct, constrained, personal, 10 * arena]),
            ("same_side", r >= 0, np.c_[direct, constrained, personal, 10 * team]),
            ("motion", r >= 0, np.c_[direct, constrained, personal, motion]),
            ("tight", r >= 0, np.c_[direct, constrained, personal, motion, 10 * arena, 10 * team]),
            ("hidden", ~clear_other, np.c_[direct, constrained, personal, motion]),
        ]:
            q = np.flatnonzero(mask & observed)
            k = np.flatnonzero(mask & ~observed)
            cost, j0 = cKDTree(extra[k]).query(extra[q], k=15, distance_upper_bound=1.6)
            u, v = np.where(np.isfinite(cost))
            ls = q[u]
            rs = k[j0[u, v]]
            idx = []
            used = set()
            for m0 in np.argsort(cost[u, v], kind="stable"):
                l0, h0 = ls[m0], rs[m0]
                if r[l0] == r[h0] or l0 in used or h0 in used or abs(nearest[l0] - nearest[h0]) > 150:
                    continue
                used.update([l0, h0])
                idx.append(m0)
            if len(idx) < 10:
                continue
            pick = np.r_[ls[idx], rs[idx]]
            est = contrast(d, r[pick], observed[pick])
            for name, flag in dict(
                hit=y["hit"],
                late=y["late"],
                back=y["back"],
                deal=y["deal"],
                win=y["win"],
                residual=y["hit"] - p["squad"]["hit"],
                distance=nearest,
                density=density,
                speed=speed,
                closing=distance_change,
            ).items():
                rows.append(dict(test="observer", model=key, scope=scope, label=name, **est(flag[pick])))


def direction(d, t, y, m, raw, rows):
    # Spectator-only response analysis. Freeze the closest surviving
    # opponent as a bearing before any response. Match on that bearing,
    # movement, earlier rotation, spacing, roster and map obstruction.
    from scipy.spatial import cKDTree

    z = read()
    n = len(t["e"])
    a = np.arange(n)
    e, i, r, age = (t[k] for k in ("e", "i", "r", "age"))

    def frame0(dt):
        return z["x"][e, z["off"].searchsorted(age + dt)]

    now, prev, old, end = map(frame0, (0, -8, -16, 16))
    actor = now[a, i]
    loc = eye(actor)
    later = end[a, i]
    live = (later[:, 5] > 0) & (z["remaining"][e] > age + 16)
    valid = age <= 48
    enemy = (now[:, :, 5] > 0) & (np.arange(10) // 5 != i[:, None] // 5)
    gap = np.where(enemy, np.linalg.norm(now[:, :, :3] - actor[:, None, :3], axis=2), np.inf)
    k = gap.argmin(1)
    radius = gap[a, k]
    before = np.linalg.norm(prev[a, k, :3] - prev[a, i, :3], axis=1)
    closing = before - radius
    speed = np.linalg.norm(now[a, k, :2] - prev[a, k, :2], axis=1) * 8
    bearing = torso(now[a, k]) - loc
    error = angle(gaze(actor), bearing)
    last = angle(gaze(prev[a, i]), bearing)
    earlier = angle(gaze(old[a, i]), bearing)
    gain = error - angle(gaze(later), bearing)
    ongoing = earlier - error
    advance = ((eye(later) - loc) * unit(bearing)).sum(1)
    motion = ((loc - eye(old[a, i])) * unit(bearing)).sum(1)
    left = gaze(actor)
    across = np.c_[-left[:, 1], left[:, 0], np.zeros(n)]
    reflected = bearing - 2 * ((bearing * across).sum(1) / ((across**2).sum(1).clip(min=0.001)))[:, None] * across
    wrong = angle(gaze(actor), reflected) - angle(gaze(later), reflected)
    with np.load(OUT / "rowanview-check-local.npz") as f:
        blocked = ~(f["check"] & enemy).any(1)
    u, s, lag, distance, _, _ = raw
    active = (s == k[u]) & (lag < 8) & (distance <= 700)
    nearest = (np.bincount(u[active], minlength=n) > 0) & t["close"]
    exposed = valid & blocked & ~t["seen"] & (radius <= 750)
    state = np.c_[
        radius / 180,
        (gap <= 700).sum(1) / 2,
        error / 60,
        (last - error).clip(-25, 25) / 30,
        ongoing.clip(-40, 40) / 40,
        closing / 30,
        speed / 130,
        t["speed"] / 180,
        t["hp"] / 100,
        t["allies"] / 4,
        t["foes"] / 4,
        t["open"],
        t["loud"] * 0.6,
        t["ready"] * 0.6,
        motion / 60,
    ]
    factors = dict(
        prior=ongoing >= 10,
        turn=(gain >= 10) & live,
        away=(gain <= -10) & live,
        mirror=(wrong >= 10) & live,
        advance=(advance > 20) & live,
        retreat=(advance < -20) & live,
        brake=(t["speed"] > 100) & (np.linalg.norm(later[:, :2] - actor[:, :2], axis=1) < 15) & live,
        live=live,
        fire=m["fire"] <= 16,
        hit=y["hit"],
        early=y["early"],
        late=y["late"],
        shoot_first=y["ahead"],
        radius=radius,
        approach=closing,
        speed=speed,
    )
    for name, flag, subset in [
        ("pulse", t["close"], exposed),
        ("nearest", nearest, exposed),
        ("pre_bin", t["prior"], exposed),
        ("post", t["post"], exposed),
        ("mid", nearest, exposed & (error >= 20) & (error <= 140)),
        ("quiet", nearest, exposed & ~t["loud"]),
    ]:
        left = np.flatnonzero(flag & subset)
        right = np.flatnonzero(~t["close"] & ~flag & subset)
        cost, choice = cKDTree(state[right]).query(state[left], k=12, distance_upper_bound=1.75)
        h, b = np.where(np.isfinite(cost))
        l0, r0 = left[h], right[choice[h, b]]
        picked = set()
        best = []
        for j0 in np.argsort(cost[h, b], kind="stable"):
            m0, n0 = l0[j0], r0[j0]
            if m0 in picked or n0 in picked or r[m0] == r[n0] or abs(radius[m0] - radius[n0]) > 140:
                continue
            best.append(j0)
            picked.update((m0, n0))
        if len(best) < 15:
            continue
        ix = np.r_[l0[best], r0[best]]
        calc = contrast(d, r[ix], flag[ix])
        for what, out in factors.items():
            rows.append(dict(test="response", scope=name, label=what, **calc(out[ix])))


def phases(d, t, y, mat, forms, p, rows):
    # Account for mutually exclusive rapid and delayed first injury.
    # Estimate conditional later injury on training clocks only. Hold
    # every eligible test row, including those injured immediately.
    from exactbridge16 import partners

    r = t["r"]
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, code = np.unique(group, return_inverse=True, return_index=True)
    splits = list(partners(d, r[ix], 0, "both", True))
    target = np.column_stack([y["late"], y["second"], y["support"], y["recover"], y["back"]])
    models = {}
    for model in ("wall", "squad", "full", "history", "other"):
        x = mat[:, forms[model]]
        reg = np.eye(x.shape[1]) * 20
        reg[0, 0] = 0
        pred = np.zeros(target.shape, float)
        for eligible, k in [(~y["early"], slice(0, 2)), (y["hit"], slice(2, 5))]:
            for tr, te in splits:
                use = tr[code] & eligible
                held = te[code]
                block = x[use]
                w = np.linalg.solve(block.T @ block + reg, block.T @ target[use, k])
                pred[held, k] = (x[held] @ w).clip(0, 1)
        pred[:, :2] *= 1 - p[model]["early"][:, None]
        pred[:, 2:] *= p[model]["hit"][:, None]
        models[model] = dict(zip(("late", "second", "support", "recover", "back"), pred.T, strict=True))
    for name in ("late", "second", "support", "recover", "back"):
        boot = bootstrap(d, r)
        full = models["full"][name]
        for ref, estimate in [
            ("direct", p["full"][name]),
            ("squad", models["squad"][name]),
            ("history", models["history"][name]),
            ("peer", models["other"][name]),
        ]:
            l1, l2 = (full - y[name]) ** 2, (estimate - y[name]) ** 2
            rows.append(
                dict(
                    test="phase",
                    label=name,
                    model="product",
                    ref=ref,
                    n=len(r),
                    rate=y[name].mean(),
                    a=l1.mean(),
                    b=l2.mean(),
                    **boot(l2 - l1),
                )
            )
        for cut in (
            (0.2, 0.3)
            if name == "late"
            else (0.10, 0.15)
            if name == "second"
            else (0.25, 0.4, 0.5)
            if name == "back"
            else ()
        ):
            q = np.flatnonzero(full >= cut)
            if len(q) < 10:
                continue
            k = q[first(r[q], t["clock"][q], full[q])]
            rows.append(
                dict(
                    test="phase_alert",
                    scope=str(cut),
                    label=name,
                    n=len(k),
                    rate=y[name][k].mean(),
                    a=y[name][k].sum(),
                    b=full[k].mean(),
                    half=y["early"][k].sum(),
                    second=y["second"][k].sum(),
                    **bootstrap(d, r[k])(y[name][k] - full[k]),
                )
            )
    # Retrospective conditional calibration diagnostic for the nested
    # part, separately from the all-clocks prediction score.
    for name in ("back", "support", "recover"):
        hit = y["hit"]
        valid = hit & (p["full"]["hit"] > 0.05)
        count = np.flatnonzero(valid)
        estimated = models["full"][name][count] / p["full"]["hit"][count]
        for label, ko in [("all", count >= 0), ("close", t["close"][count]), ("none", ~t["close"][count])]:
            obs = y[name][count[ko]].astype(float)
            pred = estimated[ko]
            rows.append(
                dict(
                    test="conditional",
                    scope=label,
                    label=name,
                    n=len(obs),
                    a=obs.mean(),
                    b=pred.mean(),
                    **bootstrap(d, r[count[ko]])(obs - pred),
                )
            )
    return models


def support(d, t, y, m, p, rows):
    # Retrospective outcomes only. Keep the original horizon and
    # distinguish immediate risk from later loss and ally intervention.
    for scope, mask in [
        ("hit", y["hit"]),
        ("late", y["late"]),
        ("early", y["early"]),
        ("multi", y["hit"] & (t["allies"] > 1)),
        ("early_multi", y["early"] & (t["allies"] > 1)),
    ]:
        k = np.flatnonzero(mask)
        for label, signal in [("answer", y["answer"]), ("support", y["support"]), ("survive", ~y["lost"])]:
            if min(signal[k].sum(), (~signal[k]).sum()) < 8:
                continue
            est = contrast(d, t["r"][k], signal[k])
            for name, v in dict(
                win=y["win"], residual=y["win"] - p["full"]["win"], hp=t["hp"], lead=m["incoming"] / 64
            ).items():
                rows.append(dict(test="help", scope=scope, label=name, model=label, **est(v[k])))


def main():
    rows = []
    d, t, y, m, p, raw, src, by, unblocked, _, _ = solve(rows)
    scores(d, t, y, p, rows)
    alerts(d, t, y, m, p, rows)
    audit(d, t, y, m, p, raw, src, by, unblocked, rows)
    support(d, t, y, m, p, rows)
    observer(d, t, y, p, rows)
    direction(d, t, y, m, raw, rows)
    pd.DataFrame(rows).to_csv(OUT / "rowanview.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
