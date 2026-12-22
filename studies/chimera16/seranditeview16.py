"""Serandite. How long is the opening before a helper's first shot?

Development, both teams. Broaden Pectolite to each living teammate of
a Refugegrid wounded player, including lethal wounds. Find the first
estimated single rival screen after an empty sample eight ticks before,
between +8 and +40 ticks following injury. Require no helper gunshot in
the 32 ticks through contact. Keep the earliest qualifying contact per
round and helper. Overlapping wounds tie-break by most recent injury
then lowest victim slot. The screen need not be the attacker. Initial
contact is a sampled onset, neither player perception nor the absolute
first engagement. Scope, flash, smoke and map ray rules as in Pectolite.

Refit at contact, +8 and +16 ticks. At later landmarks require no shot
through reading and active play with the helper alive. Do not require
contact to persist, the other player to survive, or the team to have
another player. Compare only within a landmark. Follow first gunshot
by 8 or 16 ticks after reading, gun damage or gun kill on the original
contact by 32 ticks, helper survival by 32 ticks and round win. Sequence
means shot by 16 followed by damage to that contact on the shot tick
or later by 32. Trade requires the original contact gun-killed the
injured teammate between the wound and this helper's retaliatory kill
inclusive of wound and strictly before kill. Hold is estimated sight
of that original contact at the next eight-tick sample. No automatic
alignment of flash, sound or damage with human intent. Rival identity,
casualties of that particular rival and same-target sight are spectator
labels only. All model inputs are public, friendly or estimated anonymous
screen and audio cues. Earlier features use strictly available frames.

Anonymous persistence means a screen at each eight-tick update after
contact through reading. Also track current sight, acquisition after a
miss and centering on any rival within 5 or 15 degrees horizontally.
Stop uses <=60 units/s after >=100 over previous eight-tick displacement
windows. Test 40 and 80 as well. This is an average displacement proxy,
not instantaneous velocity, weapon accuracy or a key press. Thresholds
are descriptive. Group contrasts are unadjusted and residualized with
the held screen model. Neither identifies causality. At +8, slow and
fast contrast helpers at >=100 units/s at contact now at <=60 vs >60,
within continued anonymous contact. Repeat among the same rival and
separate camera or flash losses from blocked rays in spectator review.

Move includes counts, friendly resources, fire, casualties, damage and
movement through contact, plus current status. Stay adds anonymous
persistence. Current adds the latest centering without the intermediate
+8 reading. Sight adds centering to Stay. Pace adds current speed and turn speed.
Stop adds braking and threshold indicators. Lag replaces movement updates
by earlier motion. Mate uses nearest other living teammate where possible
and earlier motion otherwise. Audio adds Scorodite estimates (step 1100,
gun 2000 units, friendly-masked eight-tick bins, 30 degree direction)
at reading. Compare to the audio at contact.

A follow-up after the stopping test measures 3D centering. Lock adds
anonymous minimum angle to current estimated on-screen head or torso,
comparing one, two and five degree precision. Flat adds comparable
horizontal precision. Rotate displaces yaw by eight degrees and stale
uses the previous heading on the current screen. Fine adds this 3D block
without braking. Stage predicts Sequence as shot probability times
damage conversion conditional on that shot. Win integrates two trained
conditional predictions over the predicted Sequence probability. Held
actions never enter forecasts. Pool uses one common conditional fit
with a training-only Sequence indicator. It mixes scenario predictions
using Stage probabilities. Adjusted3d contrasts use held Fine residuals.
For sensitivity, lag4 and lag8 score cases still alive in open rounds
without a shot four and eight ticks after release. These are post hoc
scoring subsets only. They are unavailable at prediction time.

Primary Stop vs Sight at +8
for Shot. Other comparisons exploratory. Strict excludes both teams,
event and map. Teams permits map. Maps excludes the map only. Gains
are Brier reductions. 5000 paired whole-series resamples, fixed fits.
Calls use first eligible crossing per round with highest probability
on ties. Replay examples use absolute ticks and one-based team slots.
Lead in seconds to first shot. Multiple players can share one outcome.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bustamiteview16 import logits, scale
from pectoliteview16 import (
    OUT,
    agreement,
    bearing,
    body,
    bootstrap,
    camera,
    clouds,
    direction,
    eye,
    first,
    fit,
    folds,
    listen,
    load,
    norm,
    obscured,
    read,
    window,
    wrap,
)
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene

FILE = OUT / "seranditeview.csv"
AGES = np.arange(0, 65, 8)
ROSTER = np.arange(10)


def views(d, z, b):
    """Sample the friendly team's screens on a regular grid."""
    off = b["off"].searchsorted(AGES)
    np.testing.assert_array_equal(b["off"][off], AGES)
    n = len(off)
    raw = b["x"][:, off].reshape(-1, 10, 15)
    r = np.repeat(b["r"], n)
    meta = d.iloc[r].reset_index(drop=True)
    meta["seconds"] = ((b["tick"][:, None] + AGES - z["start"][b["r"], None]) / 64).ravel()
    bank = clouds(meta)
    friendly = ROSTER[None, :] // 5 == np.repeat(b["j"] // 5, n)[:, None]
    view = np.zeros((len(raw), 10, 10), bool)
    wall = np.zeros_like(view)
    for name, rows in meta.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        for start in range(0, len(rows), 3000):
            ix = rows[start : start + 3000]
            x = raw[ix]
            team = friendly[ix]
            alive = x[:, :, 5] > 0
            good = (team & alive)[:, :, None] & (~team & alive)[:, None, :]
            u, j, v = np.where(good)
            row = ix[u]
            origin = eye(raw[row, j])
            target = body(raw[row, v])
            open_ray = clear(scene, origin, target) | clear(scene, origin, eye(raw[row, v]))
            wall[row, j, v] = open_ray & ~obscured(bank, row, origin, target)
            view[ix] = camera(x, wall[ix])
        del mesh, scene, tri
    return view.reshape(-1, n, 10, 10), wall.reshape(-1, n, 10, 10)


def contacts(d, z, b, view, rows):
    opening = (view[:, 1:6].sum(3) == 1) & ~view[:, :5].any(3)
    u, k, j = np.where(opening)
    k += 1
    age = k * 8
    r = b["r"][u]
    at = b["tick"][u] + age
    a, e = window(z["raw"], r, at - 32, 32)
    fired = (e[:, 2] == j[a]) & (e[:, 4] == 1) & (e[:, 5] == 2)
    quiet = np.bincount(a[fired], minlength=len(j)) == 0
    helper = j != b["j"][u]
    active = at < z["end"][r]
    ok = np.flatnonzero(quiet & helper & active)
    key = r * 10 + j
    order = ok[np.lexsort((b["j"][u[ok]], age[ok], at[ok], key[ok]))]
    sub = order[np.unique(key[order], return_index=True)[1]]
    rows.append(
        dict(kind="selection", scope="contact", n=len(u), team=helper.sum(), unfired=len(ok), accepted=len(sub))
    )
    i = b["j"][u]
    who = view[u, k, j].argmax(1)
    print("contacts", len(sub), "rounds", len(np.unique(r[sub])), flush=True)
    return {name: values[sub] for name, values in dict(u=u, k=k, r=r, j=j, i=i, who=who, at=at, age=age).items()}


def events(z, b, t):
    r, u, j, i, who, at, age = [t[k] for k in ("r", "u", "j", "i", "who", "at", "age")]
    a, e = window(z["raw"], r, at - 32, 80)
    _, when, s, v, g, kind, hp = e.T
    lag = when - at[a]
    own = (s == j[a]) & (g == 1)
    hurt = own & (kind == 0) & (hp > 0) & (v == who[a])
    kill = own & (kind == 1) & (v == who[a])
    firing = own & (kind == 2)

    def onset(flag):
        out = np.full(len(r), 999)
        np.minimum.at(out, a[flag], lag[flag])
        return out

    shot = onset(firing)
    assert (shot > 0).all()
    vfall = z["fall"][r, i]
    t.update(
        shot=shot,
        damage=onset(hurt & (lag > 0)),
        kill=onset(kill & (lag > 0)),
        fall=z["fall"][r, j] - at,
        rival=z["fall"][r, who] - at,
        end=z["end"][r] - at,
        victim=vfall - at,
        can_trade=(z["by"][r, i] == who) & (vfall >= b["tick"][u]),
    )
    own_team = (s >= 0) & (s // 5 == j[a] // 5) & (s != j[a])
    volley = own_team & (kind == 2) & (g == 1)
    injury = (s >= 0) & (v == j[a]) & (s // 5 != j[a] // 5) & (kind == 0) & (hp > 0) & (g == 1)

    def counts(flag):
        return np.bincount(a[flag], minlength=len(r))

    for delay in (0, 8, 16):
        cur = (lag > delay - 16) & (lag <= delay)
        previous = (lag <= delay) & (lag > delay - 32)
        t["damage" + str(delay)] = onset(hurt & (lag > delay))
        t["action" + str(delay)] = np.c_[
            counts(volley & cur), counts(volley & previous), counts(injury & cur), counts(injury & previous)
        ]
    return t


def centered(x, visible, actor):
    n = len(actor)
    a = x[np.arange(n), actor]
    diff = body(x) - eye(a)[:, None]
    angle = abs(wrap(bearing(diff) - a[:, 3, None]))
    horizontal = np.where(visible, angle, np.inf).min(1)
    closest = horizontal.clip(max=60)
    seen = visible.any(1)
    return np.c_[seen, visible.sum(1), horizontal <= 5, horizontal <= 15, closest, agreement(closest, 0) * seen]


def precision(x, visible, j, yaw, pitch, flat=False):
    """Only anonymous on-screen angular summaries leave this measurement."""
    actor = x[np.arange(len(j)), j]
    gaze = direction(yaw, -pitch)
    origin = eye(actor)[:, None]

    def angle(point):
        gap = point - origin
        if flat:
            return abs(wrap(bearing(gap) - yaw[:, None]))
        dot = (gap * gaze[:, None]).sum(2) / norm(gap).clip(min=1)
        return np.rad2deg(np.arccos(dot.clip(-1, 1)))

    offset = np.minimum(angle(eye(x)), angle(body(x)))
    nearest = np.where(visible, offset, np.inf).min(1)
    return np.c_[nearest <= 1, nearest <= 2, nearest <= 5, np.exp(-nearest / 2)]


def motion(now, prev, before):
    latest = now[:, :2] - prev[:, :2]
    prior = prev[:, :2] - before[:, :2]
    speed = norm(latest) * 8
    earlier = norm(prior) * 8
    yaw = abs(wrap(now[:, 3] - prev[:, 3]))
    turn = abs(wrap(prev[:, 3] - before[:, 3]))
    pace = np.c_[speed, yaw, turn, earlier]
    slowing = speed < earlier * 0.6
    slow = (earlier >= 100) & (speed <= 60)
    decel = np.c_[
        pace,
        (earlier - speed).clip(min=0),
        speed <= 60,
        slow,
        slowing,
        (latest * prior).sum(1) < 0,
        norm(latest - prior),
        yaw < 5,
    ]
    return pace, decel


def audio(z, b, t, delay, yaw):
    n = len(yaw)
    cues = np.zeros((n, 2, 4, 2))
    for age in np.unique(t["age"]):
        q = np.flatnonzero(t["age"] == age)
        vectors = listen(b, z["raw"], t["u"][q], age + delay)
        cues[q] = vectors[np.arange(len(q)), t["j"][q] % 5]
    on = norm(cues) > 1.0e-5
    active = on.any(2)
    a = bearing(cues)[np.arange(n)[:, None], np.arange(2), on.argmax(2)]
    angle = 30 * np.rint(wrap(a - yaw[:, None]) / 30)
    return np.c_[active, on.sum(2), agreement(angle, 0) * active, (abs(angle) <= 30) & active]


def prepare(d, z, b, t, view, wall, delay, rows):
    used = (t["shot"] > delay) & (t["end"] > delay) & (t["fall"] > delay)
    rows.append(
        dict(
            kind="selection",
            scope="landmark",
            delay=delay,
            n=len(used),
            accepted=used.sum(),
            fired=(t["shot"] <= delay).sum(),
            ended=((t["shot"] > delay) & ~used).sum(),
        )
    )
    q = {k: v[used] for k, v in t.items()}
    r, u, i, j, who, at, k = [q[x] for x in ("r", "u", "i", "j", "who", "at", "k")]
    n = len(j)
    w = np.arange(n)
    now = at + delay
    ix = k + delay // 8

    def pose(dt):
        return b["x"][u, b["off"].searchsorted(q["age"] + dt)]

    opening = pose(0)
    old = pose(-8)
    past = pose(-16)
    current = pose(delay)
    prev = pose(delay - 8)
    before = pose(delay - 16)
    me = current[w, j]
    actor = opening[w, j]
    np.testing.assert_array_equal(me[:, 5] > 0, np.ones(len(j), bool))
    initial = view[u, k, j]
    latest = view[u, ix, j]
    seen = latest.any(1)
    same = latest[w, who]
    visible = wall[u, ix, j, who]
    steps = k[:, None] + np.arange(1 + delay // 8)
    all_screens = view[u[:, None], steps, j[:, None]]
    held = all_screens.any(2).all(1)
    true_held = all_screens[w[:, None], np.arange(steps.shape[1]), who[:, None]].all(1)
    # Access to ground truth identity ends at labels and diagnostic masks.
    shot = q["shot"] - delay
    hit = q["damage" + str(delay)] - delay
    kill = q["kill"] - delay
    assert (shot > 0).all()
    y = dict(
        shot=shot <= 16,
        fast=shot <= 8,
        later=shot <= 32,
        hold=view[u, ix + 1, j, who],
        hit=(hit > 0) & (hit <= 32),
        kill=(kill > 0) & (kill <= 32),
        sequence=(shot <= 16) & (hit >= shot) & (hit <= 32),
        trade=(kill > 0) & (kill <= 32) & q["can_trade"] & (q["kill"] > q["victim"]),
        safe=q["fall"] > delay + 32,
        win=d.win.to_numpy()[r] != j // 5,
    )
    assert not (y["sequence"] & ~(y["shot"] & y["hit"])).any()
    assert not (y["trade"] & ~y["kill"]).any()
    assert (true_held <= held).all()
    live = current[:, :, 5] > 0
    team = ROSTER[None, :] // 5 == j[:, None] // 5
    mates = live & team & (ROSTER[None, :] != j[:, None])
    other = live & ~team
    near = norm(current[:, :, :3] - me[:, None, :3])
    peer = np.where(mates, near, np.inf).argmin(1)
    dist = np.where(mates, near, np.inf).min(1).clip(max=2048)
    start_motion, prior = motion(actor, old[w, j], past[w, j])
    pace, decel = motion(me, prev[w, j], before[w, j])
    peer_motion = motion(current[w, peer], prev[w, peer], before[w, peer])[1]
    peer_motion = np.where(mates.any(1)[:, None], peer_motion, prior)
    speed, initial_speed = pace[:, 0], start_motion[:, 0]
    first_center = centered(opening, initial, j)
    last_center = centered(current, latest, j)
    team_sight = (view[u, ix].any(2) & mates).sum(1)
    status = np.c_[
        j // 5,
        q["age"],
        (now - z["start"][r]) / 64,
        now >= z["plant"][r],
        mates.sum(1),
        other.sum(1),
        dist,
        live[w, i],
        (current[:, :, 5] * mates).sum(1),
        team_sight,
        q["action" + str(delay)],
        me[:, 5:12],
        me[:, 14] > 0,
        first_center,
        start_motion,
    ]
    # Apply the same total turn and pitch controls in all arms.
    turn = abs(wrap(me[:, 3] - actor[:, 3]))
    aim = np.c_[status, turn, abs(me[:, 4] - actor[:, 4]), actor[:, 5] - me[:, 5]]
    sight = np.c_[aim, last_center, held, all_screens.any(2).sum(1)]
    stop = np.c_[sight, decel]
    precise = precision(current, latest, j, me[:, 3], me[:, 4])
    flat = precision(current, latest, j, me[:, 3], me[:, 4], True)
    shifted = precision(current, latest, j, me[:, 3] + np.random.default_rng(16).choice([-8, 8], n), me[:, 4])
    stale = precision(current, latest, j, prev[w, j, 3], prev[w, j, 4])
    current_audio = audio(z, b, q, delay, me[:, 3])
    previous_audio = audio(z, b, q, 0, actor[:, 3])
    forms = dict(
        move=aim,
        stay=np.c_[aim, seen, held, all_screens.any(2).sum(1)],
        current=np.c_[aim, last_center],
        lock=np.c_[stop, precise],
        fine=np.c_[sight, precise],
        flat=np.c_[stop, flat],
        rotate=np.c_[stop, shifted],
        stale=np.c_[stop, stale],
        sight=sight,
        pace=np.c_[sight, pace],
        stop=stop,
        lag=np.c_[sight, prior],
        mate=np.c_[sight, peer_motion],
        audio=np.c_[stop, current_audio],
        old=np.c_[stop, previous_audio],
    )
    assert all(np.isfinite(x).all() for x in forms.values())
    rapid = initial_speed >= 100
    slow = speed <= 60
    active = rapid & held
    fired = q["action" + str(delay)][:, 0] > 0
    fresh_fire = current_audio[:, 1] > 0
    last_opp = q["rival"] > delay
    not_hit = q["action" + str(delay)][:, 3] == 0
    first_mask = np.isin(w, first(r, now, np.zeros(n), w >= 0))
    masks = dict(
        all=w >= 0,
        first=first_mask,
        held=held,
        initial_fast=rapid,
        true_held=true_held,
        same=same,
        shown=seen,
        locked=precise[:, 1] > 0,
        lock_stop=active & slow & (precise[:, 1] > 0),
        lock_move=active & ~slow & (precise[:, 1] > 0),
        unlocked=seen & (precise[:, 1] == 0),
        lag4=(shot > 4) & (q["fall"] > delay + 4) & (q["end"] > delay + 4),
        lag8=(shot > 8) & (q["fall"] > delay + 8) & (q["end"] > delay + 8),
        lost=~seen,
        clear_lost=~seen & last_opp & visible,
        blocked=~seen & last_opp & ~visible,
        eliminated=~seen & ~last_opp,
        quiet=not_hit,
        ally_fire=fired,
        gun=fresh_fire,
        step=current_audio[:, 0] > 0,
        ct=j >= 5,
        t=j < 5,
        early_source=(q["victim"] <= 0),
        unhurt=not_hit & held,
        stopped=active & slow,
        continued=active & ~slow,
        true_stop=true_held & rapid & slow,
        true_move=true_held & rapid & ~slow,
        stopped40=active & (speed <= 40),
        continued40=active & (speed > 40),
        stopped80=active & (speed <= 80),
        continued80=active & (speed > 80),
        lost_stop=rapid & ~seen & slow,
        lost_move=rapid & ~seen & ~slow,
        steady=held & (initial_speed < 100) & slow,
        center=held & (last_center[:, 2] > 0),
        edge=held & (last_center[:, 2] == 0),
        center_stop=active & slow & (last_center[:, 2] > 0),
        center_move=active & ~slow & (last_center[:, 2] > 0),
        off_stop=active & slow & (last_center[:, 2] == 0),
        off_move=active & ~slow & (last_center[:, 2] == 0),
        reopened=seen & ~held,
        still_live=last_opp,
        dead_friend=q["victim"] <= delay,
    )
    q.update(
        now=now,
        lag=shot,
        speed=speed,
        lock=precise[:, 1] > 0,
        future_hit=hit,
        start_speed=initial_speed,
        true_held=true_held,
        same=same,
        held=held,
        center=last_center[:, 2] > 0,
    )
    print(
        "release",
        delay,
        n,
        "initial speed",
        rapid.sum(),
        "held",
        held.sum(),
        "stopped",
        masks["stopped"].sum(),
        flush=True,
    )
    return q, y, forms, masks


def describe(rows, d, q, y, m, p, delay):
    for name, mask in m.items():
        if not mask.any():
            continue
        lag = q["lag"][mask & y["shot"]]
        rows.append(
            dict(
                kind="groups",
                delay=delay,
                scope=name,
                n=mask.sum(),
                rounds=len(np.unique(q["r"][mask])),
                exact=q["true_held"][mask].sum(),
                center=q["center"][mask].sum(),
                speed=q["speed"][mask].mean(),
                opening=q["start_speed"][mask].mean(),
                **{key: v[mask].sum() for key, v in y.items()},
                lead=np.median(lag) / 64 if len(lag) else np.nan,
            )
        )
    if not delay:
        return
    pairs = [
        ("held", "lost"),
        ("lock_stop", "lock_move"),
        ("blocked", "clear_lost"),
        ("stopped", "continued"),
        ("true_stop", "true_move"),
        ("stopped40", "continued40"),
        ("stopped80", "continued80"),
        ("lost_stop", "lost_move"),
        ("center_stop", "center_move"),
        ("off_stop", "off_move"),
    ]
    for left, right in pairs:
        if min(m[left].sum(), m[right].sum()) < 3:
            continue
        keep = m[left] | m[right]
        g, levels = pd.factorize(d.series.iloc[q["r"][keep]])
        n = len(levels)
        draws = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)

        def rate(mask, val, g=g, draws=draws):
            mass = np.bincount(g, mask)
            count = np.bincount(g, mask * val)
            den = draws @ mass
            return count.sum() / mass.sum(), (draws @ count) / np.where(den > 0, den, np.nan)

        for j, (key, val) in enumerate(y.items()):
            if key not in ("shot", "fast", "hit", "sequence", "win"):
                continue
            for kind in ("contrast", "adjusted", "adjusted3d"):
                if kind == "adjusted3d" and left not in ("stopped", "true_stop", "lock_stop"):
                    continue
                if kind == "adjusted" and left in ("held", "blocked"):
                    continue
                control = "fine" if kind == "adjusted3d" else "sight"
                v = val.astype(float) if kind == "contrast" else val - p[control][:, j]
                a, ab = rate(m[left][keep], v[keep])
                b, bb = rate(m[right][keep], v[keep])
                low, high = np.nanquantile(ab - bb, [0.025, 0.975])
                rows.append(
                    dict(
                        kind=kind,
                        scope=left,
                        ref=right,
                        delay=delay,
                        target=key,
                        n=m[left].sum(),
                        comparison=m[right].sum(),
                        series=n,
                        observed=a,
                        base=b,
                        gain=a - b,
                        low=low,
                        high=high,
                    )
                )


def alerts(rows, d, q, y, m, p, delay):
    r = q["r"]
    for name in ("move", "sight", "stop", "lock"):
        if name not in p:
            continue
        probs = p[name][:, 0]
        for cut in (0.3, 0.5, 0.7):
            ix = first(r, q["now"], probs, probs >= cut)
            if not len(ix):
                continue
            good = ix[y["shot"][ix]]
            rows.append(
                dict(
                    kind="call",
                    delay=delay,
                    target="shot",
                    model=name,
                    n=len(ix),
                    rounds=len(np.unique(r)),
                    cut=cut,
                    pred=probs[ix].mean(),
                    observed=len(good) / len(ix),
                    hits=len(good),
                    long_lead=(q["lag"][good] > 8).sum(),
                    miss=len(ix) - len(good),
                    lead=np.median(q["lag"][good]) / 64 if len(good) else np.nan,
                    hit=y["hit"][ix].sum(),
                    sequence=y["sequence"][ix].sum(),
                    win=y["win"][ix].sum(),
                )
            )
            if delay != 8 or name not in ("stop", "lock") or cut != 0.5:
                continue
            for label, choose in dict(hit=y["sequence"], miss=~y["shot"]).items():
                u = ix[choose[ix] & m["stopped"][ix]]
                if not len(u):
                    continue
                control = "sight" if name == "stop" else "stop"
                j = u[(probs[u] - p[control][u, 0]).argmax()]
                game = d.iloc[r[j]]
                print(
                    "example",
                    name,
                    label,
                    game.pair,
                    game["map"],
                    game["round"],
                    q["now"][j],
                    "CT" if q["j"][j] >= 5 else "T",
                    "wounded",
                    q["i"][j] % 5 + 1,
                    "helper",
                    q["j"][j] % 5 + 1,
                    {
                        key: round(float(q[key][j]), 2)
                        for key in ("start_speed", "speed", "center", "lock", "true_held")
                    },
                    "shot",
                    q["lag"][j] if q["lag"][j] <= 32 else None,
                    "hit",
                    q["future_hit"][j] if q["future_hit"][j] <= 32 else None,
                    "win",
                    int(y["win"][j]),
                    "prob",
                    round(float(probs[j]), 3),
                    flush=True,
                )


def stage(x, y, p, group, cv):
    direct = p["lock"]
    probs = direct.copy()
    pooled = direct.copy()
    j = list(y).index("sequence")
    win = list(y).index("win")
    for train, test in cv:
        left, right = train[group], test[group]

        def conditional(target, mask, left=left, right=right):
            sub = left & mask
            a, b = scale(x, sub, right)
            beta = logits(a, y[target][sub, None].astype(float), steps=14)
            return expit(b @ beta)[:, 0]

        seq = direct[right, 0] * conditional("sequence", y["shot"])
        probs[right, j] = seq
        probs[right, win] = seq * conditional("win", y["sequence"]) + (1 - seq) * conditional("win", ~y["sequence"])
        # Model only the branch effect separately, sharing all other coefficients.
        a, b = scale(x, left, right)
        flag = y["sequence"][left].astype(float)
        mean = flag.mean()
        sigma = max(0.05, flag.std())
        encoded = np.clip((flag - mean) * 2 / sigma, -5, 5)
        beta = logits(np.c_[a, encoded], y["win"][left, None].astype(float), steps=14)
        common = (b @ beta[:-1])[:, 0]
        yes = expit(common + beta[-1, 0] * min(5, (1 - mean) * 2 / sigma))
        no = expit(common - beta[-1, 0] * min(5, mean * 2 / sigma))
        pooled[right, win] = seq * yes + (1 - seq) * no
    assert np.isfinite(probs).all() and (probs[:, j] <= direct[:, 0]).all()
    assert np.isfinite(pooled).all()
    p["pool"] = pooled
    p["stage"] = probs


def evaluate(rows, d, q, y, m, p, delay, split):
    if split == "strict":
        describe(rows, d, q, y, m, p, delay)
        alerts(rows, d, q, y, m, p, delay)
    tests = [
        ("sight", "move"),
        ("stay", "move"),
        ("sight", "stay"),
        ("sight", "current"),
        ("lock", "stop"),
        ("lock", "flat"),
        ("lock", "stale"),
        ("lock", "rotate"),
        ("lock", "fine"),
        ("stage", "lock"),
        ("pool", "lock"),
        ("pool", "stage"),
        ("stop", "sight"),
        ("pace", "sight"),
        ("stop", "pace"),
        ("stop", "lag"),
        ("stop", "mate"),
        ("audio", "stop"),
        ("audio", "old"),
    ]
    r = q["r"]
    for scope in ("all", "first", "initial_fast", "held", "true_held", "quiet", "lost", "ct", "t", "lag4", "lag8"):
        if split != "strict" and scope != "all":
            continue
        mask = m[scope]
        if not mask.any():
            continue
        ci = bootstrap(d, r[mask])
        for name, ref in tests:
            if name not in p or ref not in p:
                continue
            if scope != "all" and (name, ref) not in (("stop", "sight"), ("sight", "move"), ("lock", "stop")):
                continue
            if not delay and (name, ref) not in (
                ("stop", "sight"),
                ("lock", "stop"),
                ("stage", "lock"),
                ("pool", "lock"),
            ):
                continue
            for j, (key, val) in enumerate(y.items()):
                if name == "pool" and key != "win":
                    continue
                if name == "stage" and key not in ("sequence", "win"):
                    continue
                if (
                    name in ("stay", "pace", "audio") or ref in ("current", "lag", "mate", "rotate", "stale", "flat")
                ) and key not in ("fast", "shot", "hit", "win"):
                    continue
                if scope != "all" and key not in ("shot", "hit", "hold", "sequence", "win"):
                    continue
                old = (p[ref][mask, j] - val[mask]) ** 2
                pred = p[name][mask, j]
                loss = (pred - val[mask]) ** 2
                rows.append(
                    dict(
                        kind="score",
                        delay=delay,
                        scope=scope,
                        target=key,
                        split=split,
                        model=name,
                        ref=ref,
                        n=mask.sum(),
                        rounds=len(np.unique(r[mask])),
                        score=loss.mean(),
                        base=old.mean(),
                        observed=val[mask].mean(),
                        pred=pred.mean(),
                        **ci(old - loss),
                    )
                )


def main():
    d, z = load()
    b = read()
    rows = []
    view, wall = views(d, z, b)
    t = events(z, b, contacts(d, z, b, view, rows))
    for delay in (0, 8, 16):
        q, y, forms, masks = prepare(d, z, b, t, view, wall, delay, rows)
        group, plan = folds(d, q["r"])
        truth = np.column_stack(list(y.values())).astype(float)
        for split, cv in plan.items():
            use = {
                key: v
                for key, v in forms.items()
                if (split == "strict" or key in ("move", "sight", "pace", "stop", "stay", "lock", "fine", "flat"))
                and (delay or key in ("move", "sight", "stop", "lock"))
            }
            p = fit(use, truth, group, cv)
            stage(use["lock"], y, p, group, cv)
            print(
                delay,
                split,
                {key: round(float(((x[:, 0] - truth[:, 0]) ** 2).mean()), 6) for key, x in p.items()},
                flush=True,
            )
            evaluate(rows, d, q, y, masks, p, delay, split)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
