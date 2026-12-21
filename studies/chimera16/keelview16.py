"""Personal teammate review after fresh preplant firearm injury.

Development episodes from refugegrid16. At impact and, separately, 32 ticks
later, require a living victim j and living other teammate i nearest by 3D
distance at that clock. At +32 require still preplant and no second opposing
firearm injury to j through this cutoff. No requirement on shooter survival
or sight. The changing at-risk sets cannot be compared as interventions.

Assume friendly telemetry and public alive counts. No unseen opponent
position, identity or aim enters forecasts. Possible screen presence collapses
to a boolean after static rays, ellipsoid smoke, sampled scope, nominal FOV
and a conservative positive flash field mask. Team fire uses weapon_fire.
For local step activity, interpolate at player_sound step ticks using only
samples up through cutoff. Use a nominal 1100-unit radius. Count a possible
anonymous pulse if no friendly pulse matches in the same eight-tick bin.
Absent messages give zeros. Potential exposure says nothing definitive
about hearing or communication. Self and ally refer to i and j respectively.

Direct models use state (clock, health, equipment, count and proximity),
position (also ally angles and access), current (also shots and sight), flow
(latest half-second motion) or lag (earlier motion). Active adds older fire
and sight to flow. Full adds step proxies for each player vs past substitutes
from the previous half second. Line tests static overlap of j's forward
corridor with i's facing and sightline at hypothetical points. Rotated aims
backward and stale uses j's previous pose. Corridors ignore flash and smoke.

All horizons relative to cutoff. Late is j taking another opposing gun hit
with a unique source in ticks 64..192 and no intervening opposing gun hit.
None adds no friendly gun damage by another ally including i to that new
source in the next 1..64 ticks. Viable adds i surviving through that hit
and avoiding gun injury before tick 64. Clear also requires neither i nor j
fires a gun in ticks 1..63. Early means j hit in 1..63. Assist and own mean
late with a response from any other ally or from i. Reply is i hitting the
original attacker within one second. Safe requires neither i nor j dies
or takes opposing gun damage through three seconds or round end. Full is
the number of strict successes with a complete second to respond. Safe_long
counts safe outcomes in the long_window subset observed for three seconds.

Ridge fits by age excluding both test teams, event and map. Conditional
reply fits use training late cases only, applied prospectively. Shallow
models add fire and sight (base), steps (shared), earlier steps (past) or
motion (move) to a compact state. Stage factors clear via availability
(neither fires, neither takes opposing firearm damage, i survives the first
63 ticks) times conditional success among available training examples.
Update refits among +32 cases with unchanged nearest ally. Freeze impact
information or update cue, movement and state blocks on those same cases.
Positive Brier gain favors the named model. Intervals resample series at
fixed predictions. Screen estimates, movement and outcomes are descriptive.

Rule uses all episodes. First and call use first eligible per round sorted
by cutoff then j. Lead is median seconds on successes. Target_only requires
no shot by i or j at ages 0..31 and a step proxy for j only in those bins.
Both, neither and observer_only keep no shot. Previous moves step activity
one bin earlier, short and wide change radius to 800 and 1400, raw omits
friendly discount. These exploratory rules were inspected on this sample.
Match without replacement by series, side and nearby state from different
rounds. Caliper adds a maximum difference of 200 units in pair spacing.
Residual subtracts the compact base forecast. Uncertainty is pointwise.

Race targets i hurting the original attacker in the next second strictly
before either player takes opposing gun damage or dies. Protected also
requires safety for three seconds or until round end. Fresh means i did
not fire in the last half second. Race lead is time to i hitting the
attacker, including ongoing exchanges and without guaranteed warning.

Local deck keys use absolute demo tick, age from injury and zero-based slots.
Risk, clear and safe are full predictions. Clean, delay and settle are
compact shared predictions. Stage is factored clear. Reply and own in the
deck are conditional reply probabilities. Outcome-only keys include lag
(next gun injury), istruck, mine, answer, responder, src, valid, repeat,
initial_reply, engage, trigger, ifire, jfire, ifall, jfall, window and full.
Missing times use 999. Answer and mine are relative to the second impact.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from coveview16 import identities
from history16 import OUT, development
from refugegrid16 import read
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene


def norm(u):
    return np.linalg.norm(u, axis=-1)


def pairs(z):
    e = np.repeat(np.arange(len(z["r"])), 2)
    age = np.tile([0, 32], len(z["r"]))
    j = z["j"][e]
    k = np.searchsorted(z["off"], age)
    pose = z["x"][e, k]
    query = np.arange(10)
    live = pose[:, :, 5] > 0
    mates = (query // 5 == j[:, None] // 5) & (j[:, None] != query) & live
    dist = norm(pose[:, :, :3] - pose[np.arange(len(e)), j, None, :3])
    valid = live[np.arange(len(e)), j] & mates.any(1) & (z["tick"][e] + age < z["plant"][e])
    # No requirement that the original shooter survives the impact.
    i = np.where(mates, dist, np.inf).argmin(1)
    return e[valid], age[valid], i[valid], j[valid]


def events(z, e, age, i, j):
    data = np.load(OUT / "popfire-local.npz")
    assert len(data["done"]) == 83
    raw = data["events"]
    assert np.all(np.diff(raw[:, 0]) >= 0)
    n = len(e)
    tick = z["tick"][e] + age
    shot = np.zeros((n, 2, 10), int)
    step = np.zeros((n, 2, 2), bool)
    radius = np.zeros((n, 3, 2), bool)
    next_fire = np.full((n, 2), 999)
    incoming = next_fire.copy()
    died = next_fire.copy()
    response = np.full(n, 999)
    mine = response.copy()
    responder = np.full(n, -1)
    src = np.full(n, -1)
    repeat = np.zeros(n, bool)
    ok = np.ones(n, bool)
    initial_reply = mine.copy()
    first_impact_fire = mine.copy()
    for u, v in enumerate(e):
        a, b = np.searchsorted(raw[:, 0], [z["r"][v], z["r"][v] + 1])
        _, when, f, g, gun, kind, hp = raw[a:b].T
        dt = when - tick[u]
        fire = (gun == 1) & (kind == 2) & (f >= 0)
        damage = (gun == 1) & (f >= 0) & (kind == 0) & (hp > 0) & (g >= 0) & (f // 5 != g // 5)
        assert ((dt == -age[u]) & damage & (g == j[u]) & (f == z["i"][v])).any()
        if ((dt > -age[u]) & (dt <= 0) & damage & (g == j[u])).any():
            ok[u] = False
            continue
        now = (dt <= 0) & (dt > -64)
        use = fire & now
        np.add.at(shot[u], (-dt[use] // 32, f[use]), 1)
        # Keep only anonymous pulse bins without simultaneous friendly steps.
        take = np.flatnonzero(now & (kind == 3) & (f >= 0))
        if len(take):
            times = age[u] + dt[take]
            hi = np.searchsorted(z["off"], times)
            lo = hi - 1
            w = ((times - z["off"][lo]) / (z["off"][hi] - z["off"][lo]))[:, None, None]
            x = z["x"][v, lo, :, :3] * (1 - w) + z["x"][v, hi, :, :3] * w
            for k, who in enumerate([i[u], j[u]]):
                dist = norm(x[:, who] - x[np.arange(len(take)), f[take]])
                heard = (f[take] != who) & (dist <= 1100)
                inds = -dt[take] // 8
                pulses = np.bincount(inds[heard], minlength=8) > 0
                own = heard & (f[take] // 5 == who // 5)
                peers = np.bincount(inds[own], minlength=8) > 0
                step[u, k] = (pulses & ~peers).reshape(2, 4).any(1)
                for m, rad in enumerate([800, 1400, 1100]):
                    listen = (f[take] != who) & (dist <= rad) & (inds < 4)
                    act = np.bincount(inds[listen], minlength=4) > 0
                    team = listen & (f[take] // 5 == who // 5)
                    own_bits = np.bincount(inds[team], minlength=4) > 0
                    radius[u, m, k] = (act & ~own_bits).any() if m < 2 else act.any()
        later = (dt >= 1) & (dt <= 192)
        for k, who in enumerate([i[u], j[u]]):
            next_fire[u, k] = dt[later & fire & (f == who)].min(initial=999)
            incoming[u, k] = dt[later & damage & (g == who)].min(initial=999)
            died[u, k] = dt[later & (kind == 1) & (g == who)].min(initial=999)
        initial_reply[u] = dt[later & damage & (f == i[u]) & (g == z["i"][v])].min(initial=999)
        lag = incoming[u, 1]
        if lag == 999:
            continue
        IDs = np.unique(f[(dt == lag) & damage & (g == j[u])])
        if len(IDs) != 1:
            continue
        src[u] = IDs[0]
        repeat[u] = src[u] == z["i"][v]
        help = (dt > lag) & (dt <= lag + 64) & damage & (g == src[u]) & (f // 5 == i[u] // 5) & (f != j[u])
        if help.any():
            response[u] = dt[help].min() - lag
            mine[u] = (dt[help & (f == i[u])] - lag).min(initial=999)
            who = np.unique(f[help & (dt == lag + response[u])])
            responder[u] = who[0] if len(who) == 1 else -2
        first_impact_fire[u] = dt[later & damage & (f == i[u]) & (g == src[u])].min(initial=999)
    return (
        ok,
        dict(shots=shot, steps=step, radius=radius),
        dict(
            lag=incoming[:, 1],
            istruck=incoming[:, 0],
            mine=mine,
            answer=response,
            responder=responder,
            src=src,
            valid=src >= 0,
            repeat=repeat,
            initial_reply=initial_reply,
            engage=first_impact_fire,
            trigger=next_fire.min(1),
            ifire=next_fire[:, 0],
            jfire=next_fire[:, 1],
            ifall=died[:, 0],
            jfall=died[:, 1],
            window=z["remaining"][e] >= age + 192,
            full=z["remaining"][e] >= age + incoming[:, 1] + 64,
        ),
    )


def assemble():
    path = OUT / "keelview-audit-local.npz"
    z = read()
    e, age, i, j = pairs(z)
    if not path.exists():
        ok, cues, u = events(z, e, age, i, j)
        np.savez_compressed(path, e=e, age=age, i=i, j=j, ok=ok, **cues, **u)
    with np.load(path) as f:
        for key, v in dict(e=e, age=age, i=i, j=j).items():
            np.testing.assert_array_equal(f[key], v)
        ok = f["ok"]
        t = dict(r=z["r"][e[ok]], tick=z["tick"][e[ok]] + age[ok], e=e[ok], age=age[ok], i=i[ok], j=j[ok])
        c = {key: f[key][ok] for key in ("shots", "steps", "radius")}
        u = {key: f[key][ok] for key in f.files if key not in (*c, *t, "ok")}
    return z, t, c, u


def labels(u):
    valid = u["valid"]
    lag = u["lag"]
    late = valid & (lag >= 64)
    none = late & (u["answer"] > 64)
    clear = none & (u["trigger"] >= 64) & (u["istruck"] >= 64) & (u["ifall"] > lag)
    viable = none & (u["ifall"] > lag) & (u["istruck"] >= 64)
    return dict(
        late=late,
        none=none,
        clear=clear,
        viable=viable,
        early=lag < 64,
        hit=valid,
        assist=late & (u["answer"] <= 64),
        own=late & (u["mine"] <= 64),
        survival=(u["ifall"] > 192) & (u["jfall"] > 192),
        safe=(u["ifall"] > 192) & (u["jfall"] > 192) & (u["lag"] > 192) & (u["istruck"] > 192),
        reply=u["initial_reply"] <= 64,
    )


def sight(d, z, t, pos, old):
    from perception16 import frame
    from recoverfield16 import rays

    path = OUT / "keelview-field-local.npz"
    if path.exists():
        with np.load(path) as f:
            for key in ("r", "tick", "i", "j"):
                np.testing.assert_array_equal(f[key], t[key])
            return f["presence"], f["ray"], f["probe"]
    r = t["r"]
    clock = (t["tick"] - z["start"][t["e"]]) / 64
    meta = d.iloc[r].reset_index(drop=True)
    n = len(r)
    side = np.arange(10) // 5
    foe = side[:, None] != side
    u = np.arange(n)
    i = t["i"]
    j = t["j"]
    presence = []
    for pose, age in [(old, 0.5), (pos, 0)]:
        wall, smoke = rays(meta, pose, clock - age)
        wide = frame(pose, pose[:, :, 10] > 0)[1]
        presence.append((wall & ~smoke & wide & foe).any(-1) & (pose[:, :, 14] <= 0))
    ray = (wall & ~smoke)[u, i, j]
    presence = np.stack(presence, axis=1)
    probe = np.zeros((n, 3, 6), float)
    # Hypothetical fixed-depth points around j's current crosshair.
    for name, ix in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a = pos[ix, i[ix]]
        b = pos[ix, j[ix]]
        previous = old[ix, j[ix]]

        def eye(x):
            return x[:, :3] + np.column_stack([np.zeros((len(x), 2)), 64 - 18 * x[:, 11]])

        for offset, (origin, yaw) in enumerate(
            [(eye(b), b[:, 3]), (eye(b), b[:, 3] + 180), (eye(previous), previous[:, 3])]
        ):
            theta = np.deg2rad(yaw[:, None] + np.arange(-45, 46, 15))
            directions = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=2)
            points = (
                origin[:, None, None, :] + directions[:, :, None, :] * np.array([300, 600, 1100])[None, None, :, None]
            )

            def line(x, points=points, scene=scene):
                return clear(
                    scene, np.broadcast_to(x[:, None, None, :], points.shape).reshape(-1, 3), points.reshape(-1, 3)
                ).reshape(points.shape[:-1])

            available = line(origin)
            support = available & line(eye(a))
            offset_xy = points - eye(a)[:, None, None, :]
            facing = abs(wrap(np.rad2deg(np.arctan2(offset_xy[..., 1], offset_xy[..., 0])) - a[:, None, None, 3]))
            central = available[:, 3]
            probe[ix, offset] = np.c_[
                available.mean((1, 2)),
                central.any(1),
                support.mean((1, 2)),
                support[:, 3].any(1),
                (support & (facing < 25)).any((1, 2)),
                (available & ~support).mean((1, 2)),
            ]
        del mesh, scene, tri
    np.savez_compressed(
        path, presence=presence, ray=ray, probe=probe, **{key: t[key] for key in ("r", "tick", "i", "j")}
    )
    return presence, ray, probe


def design(d, z, t, c):
    r, i, j, e, age = [t[k] for k in ("r", "i", "j", "e", "age")]
    n = len(r)
    s = np.arange(n)
    pos = z["x"][e, np.searchsorted(z["off"], age)]
    old = z["x"][e, np.searchsorted(z["off"], age - 32)]
    prior = z["x"][e, np.searchsorted(z["off"], age - 64)]
    live = pos[:, :, 5] > 0
    side = (i[:, None] // 5 == np.arange(10) // 5) & live
    team = side.sum(1)
    opp = live.sum(1) - team
    assert (live[s, i] & live[s, j]).all()
    assert np.all((old[:, :, 5] > 0)[live]) and np.all((prior[:, :, 5] > 0)[live])
    screen, ray, probe = sight(d, z, t, pos, old)
    step = c["steps"]
    shots = c["shots"]
    delta = pos[s, j, :3] - pos[s, i, :3]
    heading = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
    gap = norm(delta)
    change = gap - norm(old[s, j, :3] - old[s, i, :3])
    angle = abs(wrap(heading - pos[s, i, 3]))
    aim = abs(wrap(pos[s, j, 3] - pos[s, i, 3]))
    facing = abs(wrap(heading - pos[s, j, 3]))
    toward = np.deg2rad(pos[s, j, 3])
    forward = np.c_[np.cos(toward), np.sin(toward)]
    sec = (t["tick"] - z["start"][e]) / 6400

    def move(slot, new, prev):
        travel = new[s, slot, :2] - prev[s, slot, :2]
        yaw = abs(wrap(new[s, slot, 3] - prev[s, slot, 3]))
        mag = norm(travel)
        radial = (travel * delta[:, :2]).sum(1) / gap.clip(min=1)
        along = (travel * forward).sum(1)
        lateral = abs(travel[:, 0] * forward[:, 1] - travel[:, 1] * forward[:, 0])
        return np.c_[mag / 100, radial / 100, along / 100, lateral / 100, yaw / 90, mag > 60, mag < 15, yaw > 25]

    def kit(slot):
        x = pos[s, slot]
        return np.c_[
            x[:, 5] / 100,
            x[:, 6] / 100,
            x[:, 7] / 5000,
            x[:, 8].clip(0, 30) / 30,
            x[:, 9],
            x[:, 10],
            x[:, 11],
            x[:, 14] > 0,
            x[:, 8] > 0,
            (old[s, slot, 5] - x[:, 5]) / 100,
        ]

    for prefix, slot, idx in [("", i, 0), ("j", j, 1)]:
        for key, value in dict(
            hp=pos[s, slot, 5],
            shot=shots[s, 0, slot] > 0,
            step=step[:, idx, 0],
            turn=abs(wrap(pos[s, slot, 3] - old[s, slot, 3])),
            seen=screen[s, 1, slot],
            travel=norm(pos[s, slot, :2] - old[s, slot, :2]),
        ).items():
            t[prefix + key] = value
    back = move(j, pos, old)
    t.update(
        gap=gap,
        change=change,
        angle=angle,
        jretreat=back[:, 1] < -0.35,
        jback=back[:, 2] < -0.35,
        ray=ray,
        covered=probe[:, 0, 4] > 0,
        team=team,
        seconds=sec * 100,
    )

    def cue(w):
        return np.c_[
            shots[s, w, i].clip(max=4) / 4,
            shots[s, w, j].clip(max=4) / 4,
            shots[s, w, i] > 0,
            shots[s, w, j] > 0,
            ((shots[:, w] > 0) & side).sum(1),
            screen[s, 1 - w, i],
            screen[s, 1 - w, j],
            (screen[:, 1 - w] & side).sum(1),
        ]

    peer = side & (np.arange(10) != i[:, None]) & (np.arange(10) != j[:, None])
    l = norm(pos[:, :, :3] - pos[s, j, None, :3])
    dist = np.exp(-l / 500) * peer
    state = np.c_[
        np.ones(n) * 4,
        i < 5,
        sec,
        sec**2,
        team,
        opp,
        opp == 1,
        team == 2,
        kit(i),
        kit(j),
        np.exp(-gap / 500),
        gap < 300,
        gap > 600,
        gap.clip(max=1500) / 1500,
        dist.max(1),
        dist.sum(1),
        (pos[:, :, 5] * side).sum(1) / 500,
    ]
    current = np.c_[angle / 90, aim / 90, facing / 90, ray, abs(delta[:, 2]) / 100]
    flow = np.c_[move(i, pos, old), back]
    lag = np.c_[move(i, old, prior), move(j, old, prior)]
    actual = np.c_[step[:, :, 0], step[:, 0, 0] & step[:, 1, 0]]
    fake = np.c_[step[:, :, 1], step[:, 0, 1] & step[:, 1, 1]]
    blocks = dict(
        state=state,
        position=current,
        cue=cue(0),
        flow=flow,
        lag=lag,
        actual=actual,
        fake=fake,
        previous=cue(1),
        line=probe[:, 0],
        rotated=probe[:, 1],
        stale=probe[:, 2],
    )
    heads = ["state", "position"]
    now = heads + ["cue"]
    active = now + ["flow", "previous"]
    full = active + ["actual"]
    groups = dict(
        state=["state"],
        position=heads,
        current=now,
        flow=now + ["flow"],
        lag=now + ["lag"],
        active=active,
        full=full,
        past=active + ["fake"],
        line=full + ["line"],
        rotated=full + ["rotated"],
        stale=full + ["stale"],
    )
    m = 0
    indices = {}
    for key, block in blocks.items():
        indices[key] = np.arange(m, m + block.shape[1])
        m += block.shape[1]
    x = np.column_stack(list(blocks.values()))
    assert np.isfinite(x).all()
    return x, {key: np.concatenate([indices[j] for j in keys]) for key, keys in groups.items()}


def drills(d, t, c, u, y, p, rows):
    r = t["r"]
    age = t["age"]
    q = ~t["shot"] & ~t["jshot"]
    step = t["step"]
    target = t["jstep"]
    front = t["angle"] < 60
    live = u["ifall"] > u["lag"]
    blocked = t["seen"] | t["jseen"]
    exposed = (u["lag"] >= 64) & (u["ifall"] >= 64) & (u["trigger"] >= 64) & (u["istruck"] >= 64)
    assert not (y["clear"] & ~exposed).any()
    n = len(age)
    state = np.c_[
        np.ones(n) * 4,
        t["team"],
        t["hp"] / 100,
        t["jhp"] / 100,
        np.exp(-t["gap"] / 500),
        t["gap"] > 600,
        t["angle"] / 90,
        t["ray"],
        t["jretreat"],
        t["jback"],
        t["seconds"] / 100,
        t["i"] < 5,
    ]
    motion = np.c_[t["change"] / 100, t["turn"] / 90, t["jturn"] / 90, t["travel"] / 125, t["jtravel"] / 125]
    pulse = np.c_[t["shot"], t["jshot"], t["seen"], t["jseen"]]

    def tones(a, b, quiet):
        return np.c_[a, b, a & b, b & ~a & quiet]

    pair = tones(step, target, q)
    lag = tones(
        c["steps"][:, 0, 1],
        c["steps"][:, 1, 1],
        (c["shots"][np.arange(n), 1, t["i"]] == 0) & (c["shots"][np.arange(n), 1, t["j"]] == 0),
    )

    def cues(v):
        return np.c_[v, v[:, 0] & v[:, 1], v[:, 2] & v[:, 3]]

    before = pulse.copy()
    previous = state.copy()
    oldmotion = motion.copy()
    e = np.full(t["e"].max() + 1, -1)
    e[t["e"][age == 0]] = np.flatnonzero(age == 0)
    prior = e[t["e"]]
    matched = (prior >= 0) & (t["i"][prior] == t["i"])
    before[matched] = pulse[prior[matched]]
    previous[matched] = state[prior[matched]]
    oldmotion[matched] = motion[prior[matched]]
    blocks = dict(
        state=state,
        motion=motion,
        now=cues(pulse),
        pair=pair,
        lag=lag,
        before=cues(before),
        previous=previous,
        oldmotion=oldmotion,
    )
    cols = {}
    m = 0
    for key, v in blocks.items():
        cols[key] = np.arange(m, m + v.shape[1])
        m += v.shape[1]

    def group(names):
        return np.concatenate([cols[key] for key in names])

    base = ["state", "now"]
    shared = base + ["pair"]
    plans = dict(state=["state"], base=base, shared=shared, past=base + ["lag"], move=shared + ["motion"])
    specs = {key: group(v) for key, v in plans.items()}
    x = np.column_stack(list(blocks.values()))
    labels = dict(clear=y["clear"], delayed=y["none"], available=exposed, safe=y["safe"], early=y["early"])
    targets = np.column_stack(list(labels.values()))
    for val in [0, 32]:
        keep = age == val
        a = r[keep]
        current = x[keep]
        fit1 = fit(d, a, current, targets[keep], specs)
        models = dict(**fit1)
        ci = bootstrap(d, a)
        # Conditional training subset only, predict everyone at test time.
        stage = identities(d, a, current, dict(shared=specs["shared"]), y["clear"][keep].astype(float), exposed[keep])
        factor = fit1["shared"][:, 2] * stage["shared"].clip(0, 1)
        for key, values in dict(
            no_step=fit1["base"][:, 0],
            stage=factor,
            clean=fit1["shared"][:, 0],
            delay=fit1["shared"][:, 1],
            settle=fit1["shared"][:, 3],
        ).items():
            p.setdefault(key, np.zeros(n))[keep] = values
        for j, name in enumerate(labels):
            pred = {key: v[:, j] for key, v in models.items()}
            comparisons = [("base", "state"), ("shared", "base"), ("shared", "past"), ("move", "shared")]
            if name == "clear":
                pred.update(stage=factor, full=p["clear"][keep])
                comparisons.extend([("stage", "shared"), ("shared", "full")])
            for key, ref in comparisons:
                loss = (pred[key] - targets[keep, j]) ** 2
                other = (pred[ref] - targets[keep, j]) ** 2
                rows.append(
                    dict(
                        score="shallow",
                        age=val,
                        task=name,
                        model=key,
                        ref=ref,
                        n=len(a),
                        rate=targets[keep, j].mean(),
                        estimate=pred[key].mean(),
                        loss=loss.mean(),
                        baseline=other.mean(),
                        **ci(other - loss),
                    )
                )
    same = matched & (age == 32)
    # Refit on the same delayed cohort. Prior covariates are frozen at
    # impact and never used for calls made at impact.
    options = dict(
        frozen=["previous", "before", "lag", "oldmotion"],
        pulse=["previous", "now", "pair", "oldmotion"],
        moved=["state", "before", "lag", "motion"],
        full=["state", "now", "pair", "motion"],
    )
    cols_all = {key: group(v) for key, v in options.items()}
    frozen = fit(d, r[same], x[same], targets[same], cols_all)
    ci = bootstrap(d, r[same])
    for j, name in enumerate(labels):
        for key, ref in [("pulse", "frozen"), ("moved", "frozen"), ("full", "frozen"), ("full", "pulse")]:
            loss = (frozen[key][:, j] - targets[same, j]) ** 2
            other = (frozen[ref][:, j] - targets[same, j]) ** 2
            rows.append(
                dict(
                    score="update",
                    age=32,
                    task=name,
                    model=key,
                    ref=ref,
                    n=same.sum(),
                    rate=targets[same, j].mean(),
                    estimate=frozen[key][:, j].mean(),
                    loss=loss.mean(),
                    baseline=other.mean(),
                    **ci(other - loss),
                )
            )
    rule = q & target & ~step
    selection = dict(
        all=age >= 0,
        no_shot=q,
        target_only=rule,
        both=q & target & step,
        observer_only=q & ~target & step,
        neither=q & ~target & ~step,
        previous=q & lag[:, 1] & ~lag[:, 0],
        front=rule & front,
        nosight=rule & ~blocked,
        near=rule & (t["gap"] <= 600),
        far=rule & (t["gap"] > 600),
        all_target=target & ~step,
        retreat=t["jretreat"],
        back=t["jback"],
        back_quiet=q & t["jback"],
        ally_closing=t["change"] < -45,
        ally_opening=t["change"] > 45,
        facing=front,
        near_facing=front & (t["gap"] <= 300),
        jcovered=t["covered"],
        cofire=t["shot"] & t["jshot"],
    )
    for level, tag in enumerate(["short", "wide", "raw"]):
        selection[tag] = q & c["radius"][:, level, 1] & ~c["radius"][:, level, 0]

    def first(k):
        # r is one per round. Simultaneous injuries resolve by slot.
        a = k[np.lexsort((t["j"][k], t["tick"][k], r[k]))]
        return a[np.unique(r[a], return_index=True)[1]]

    def summary(k, truth, prob):
        strikes = u["lag"][k]
        positive = truth[k]
        leads = strikes[positive]
        temporal = y["none"][k] & live[k] & (u["istruck"][k] >= 64)
        return dict(
            n=len(k),
            rate=positive.mean(),
            estimate=prob[k].mean(),
            correct=positive.sum(),
            false=(~positive).sum(),
            clear=y["clear"][k].sum(),
            delayed=y["none"][k].sum(),
            early=y["early"][k].sum(),
            help=y["assist"][k].sum(),
            own=y["own"][k].sum(),
            long_window=u["window"][k].sum(),
            safe_long=(u["window"][k] & y["safe"][k]).sum(),
            pairfire=(u["trigger"][k] < 64).sum(),
            viable=temporal.sum(),
            full=(u["full"][k] & y["clear"][k]).sum(),
            survival=y["survival"][k].mean(),
            safe=y["safe"][k].mean(),
            lead=np.median(leads) / 64 if len(leads) else np.nan,
            **bootstrap(d, r[k])(positive.astype(float)),
        )

    for val in [0, 32]:
        eligible = age == val
        opp = np.unique(r[eligible]).size
        for name, mask in selection.items():
            k = np.flatnonzero(eligible & mask)
            if len(k) < 10:
                continue
            for score, index in dict(rule=k, first=first(k)).items():
                rows.append(
                    dict(
                        score=score,
                        model=name,
                        age=val,
                        task="clear",
                        opportunity=opp,
                        **summary(index, y["clear"], p["clean"]),
                    )
                )
        for key, goal, cuts in [
            ("clear", "clear", [0.025, 0.05, 0.075, 0.1]),
            ("clean", "clear", [0.025, 0.05, 0.075, 0.1]),
            ("stage", "clear", [0.025, 0.05, 0.075, 0.1]),
            ("risk", "none", [0.1, 0.15, 0.2]),
            ("delay", "none", [0.1, 0.15, 0.2]),
            ("viable", "viable", [0.1, 0.15, 0.2]),
            ("safe", "safe", [0.6, 0.75, 0.8]),
            ("settle", "safe", [0.6, 0.75, 0.8]),
        ]:
            for cut in cuts:
                k = first(np.flatnonzero(eligible & (p[key] >= cut)))
                if len(k) < 20:
                    continue
                stats = summary(k, y[goal], p[key])
                if goal == "safe":
                    stats["lead"] = np.nan
                rows.append(dict(score="call", task=goal, threshold=cut, age=val, model=key, opportunity=opp, **stats))
    # Leave one map out of the realized rule precision without refitting.
    k = first(np.flatnonzero((age == 32) & rule))
    maps = d["map"].to_numpy()[r[k]]
    for name in np.unique(maps):
        rows.append(
            dict(
                score="omit",
                age=32,
                task="clear",
                model="target_only",
                scope=name,
                **summary(k[maps != name], y["clear"], p["clean"]),
            )
        )
    # One event per round per rule as above. Pair resampling by series
    # accounts for games appearing in both comparator and trigger arms.
    series = pd.factorize(d.series.iloc[r])[0]
    nseries = series.max() + 1
    boot = np.random.default_rng(161).multinomial(nseries, np.full(nseries, 1 / nseries), size=5000)
    for tag in ["both", "neither", "previous", "observer_only", "raw"]:
        b = first(np.flatnonzero((age == 32) & selection[tag]))
        for task, v in dict(
            clear=y["clear"], residual=y["clear"] - p["no_step"], available=exposed, safe=y["safe"], delayed=y["none"]
        ).items():
            values = []
            for u0 in [k, b]:
                mass = boot @ np.bincount(series[u0], minlength=nseries)
                values.append((boot @ np.bincount(series[u0], v[u0], minlength=nseries)) / mass)
            lo, hi = np.quantile(values[0] - values[1], [0.025, 0.975])
            rows.append(
                dict(
                    score="contrast",
                    model="target_only",
                    age=32,
                    ref=tag,
                    task=task,
                    n=len(k),
                    other_n=len(b),
                    rate=v[k].mean(),
                    baseline=v[b].mean(),
                    gain=v[k].mean() - v[b].mean(),
                    low=lo,
                    high=hi,
                )
            )
    # Distinct-round matches within a development series and victim
    # side, without replacement. Perform matching without future labels.
    series_map = d["map"].to_numpy()[r]
    info = np.c_[
        t["seconds"] / 40,
        t["jhp"] / 45,
        t["hp"] / 50,
        t["gap"].clip(max=1600) / 500,
        t["team"] / 2,
        t["angle"] / 90,
        t["ray"],
        t["change"] / 100,
        t["jtravel"] / 60,
        t["travel"] / 60,
        t["jturn"] / 60,
        t["turn"] / 60,
        t["seen"],
        t["jseen"],
    ]
    for name, caliper in [
        ("neither", None),
        ("both", None),
        ("previous", None),
        ("neither", 200),
        ("both", 200),
        ("previous", 200),
    ]:
        b = np.flatnonzero((age == 32) & selection[name] & ~np.isin(r, r[k]))
        options = []
        for v in k:
            possible = b[(series[b] == series[v]) & (t["i"][b] // 5 == t["i"][v] // 5)]
            if caliper is not None:
                possible = possible[abs(t["gap"][possible] - t["gap"][v]) <= caliper]
            cost = norm(info[possible] - info[v]) + (series_map[v] != series_map[possible])
            options.extend(zip(cost, np.full(len(possible), v), possible, strict=True))
        left = []
        right = []
        used = set()
        for _, a0, b0 in sorted(options):
            if r[a0] in used or r[b0] in used:
                continue
            left.append(a0)
            right.append(b0)
            used.update([r[a0], r[b0]])
        left = np.asarray(left, int)
        right = np.asarray(right, int)
        if len(left) < 10:
            continue
        ci = bootstrap(d, r[left])
        for task, v in dict(
            clear=y["clear"],
            residual=y["clear"] - p["no_step"],
            delayed=y["none"],
            early=y["early"],
            safety=y["safe"],
            gap=t["gap"],
        ).items():
            rows.append(
                dict(
                    score="match" if caliper is None else "caliper",
                    age=32,
                    model="target_only",
                    ref=name,
                    task=task,
                    n=len(left),
                    rate=v[left].mean(),
                    baseline=v[right].mean(),
                    **ci(v[left].astype(float) - v[right]),
                )
            )


def predict(d, t, x, forms, y, rows):
    n = len(x)
    targets = np.column_stack(list(y.values()))
    forecasts = {}
    for age in [0, 32]:
        m = t["age"] == age
        r = t["r"][m]
        p = fit(d, r, x[m] / 2, targets[m], forms)
        small = np.c_[
            np.ones(n) * 4,
            t["team"],
            t["gap"] < 300,
            t["gap"] > 600,
            np.exp(-t["gap"] / 500),
            t["ray"],
            t["angle"] / 100,
            t["seen"],
            t["shot"],
        ]
        for label, key in [("assist", "reply"), ("own", "own")]:
            estimates = identities(
                d,
                r,
                small[m],
                dict(base=np.arange(2), near=np.arange(5), full=np.arange(9)),
                y[label][m].astype(float),
                y["late"][m],
            )
            for name, v in estimates.items():
                forecasts.setdefault(key + "_" + name, np.zeros(n))[m] = v.clip(0, 1)
        for name, prob in p.items():
            forecasts.setdefault(name, np.zeros_like(targets, dtype=float))[m] = prob
        ci = bootstrap(d, r)
        for k, key in enumerate(y):
            if key in ("assist", "own"):
                continue
            err = {label: (a[:, k] - targets[m, k]) ** 2 for label, a in p.items()}
            for model, ref in [
                ("position", "state"),
                ("current", "position"),
                ("flow", "current"),
                ("flow", "lag"),
                ("active", "flow"),
                ("full", "active"),
                ("full", "past"),
                ("line", "full"),
                ("line", "rotated"),
                ("line", "stale"),
                ("full", "state"),
            ]:
                rows.append(
                    dict(
                        score="direct",
                        age=age,
                        model=model,
                        task=key,
                        ref=ref,
                        n=m.sum(),
                        rate=targets[m, k].mean(),
                        estimate=p[model][:, k].mean(),
                        loss=err[model].mean(),
                        baseline=err[ref].mean(),
                        **ci(err[ref] - err[model]),
                    )
                )
        eligible = m & y["late"]
        summary = bootstrap(d, t["r"][eligible])
        for label, key in [("assist", "reply"), ("own", "own")]:
            err = {v: (forecasts[key + "_" + v][eligible] - y[label][eligible]) ** 2 for v in ["full", "near", "base"]}
            for model, ref in [("near", "base"), ("full", "near")]:
                rows.append(
                    dict(
                        score="conditional",
                        age=age,
                        model=model,
                        task=key,
                        ref=ref,
                        n=eligible.sum(),
                        rate=y[label][eligible].mean(),
                        estimate=forecasts[key + "_" + model][eligible].mean(),
                        loss=err[model].mean(),
                        baseline=err[ref].mean(),
                        **summary(err[ref] - err[model]),
                    )
                )
    get = lambda key, name="full": forecasts[name][:, list(y).index(key)]
    return dict(
        late=get("late"),
        risk=get("none"),
        clear=get("clear"),
        reply=forecasts["reply_full"],
        own=np.minimum(forecasts["reply_full"], forecasts["own_full"]),
        factor=get("late") * (1 - forecasts["reply_full"]),
        viable=get("viable"),
        early=get("early"),
        safe=get("safe"),
        urgent=get("hit"),
        immediate=get("reply"),
        state=get("none", "state"),
        motion=get("none", "flow"),
        static=get("none", "position"),
        base=get("none", "current"),
    )


def intercept(d, t, x, forms, u, y, rows, p):
    # A distinct endpoint, immediate cover by i rather than a warning
    # with one second of advance notice. Same-tick damage fails the race.
    r = t["r"]
    first = u["initial_reply"]
    timely = (first <= 64) & (first < u["lag"]) & (first < u["istruck"]) & (first < u["ifall"]) & (first < u["jfall"])
    targets = dict(intercept=timely, protected=timely & y["safe"])
    p["intercept"] = np.zeros(len(r))
    for age in [0, 32]:
        k = np.flatnonzero(t["age"] == age)
        pred = fit(
            d,
            r[k],
            x[k] / 2,
            np.column_stack(list(targets.values()))[k],
            {name: forms[name] for name in ["state", "position", "current", "flow", "full", "line"]},
        )
        p["intercept"][k] = pred["full"][:, 0]
        ci = bootstrap(d, r[k])
        for col, (name, truth) in enumerate(targets.items()):
            err = {key: (a[:, col] - truth[k]) ** 2 for key, a in pred.items()}
            for model, ref in [
                ("position", "state"),
                ("current", "position"),
                ("flow", "current"),
                ("full", "current"),
                ("line", "full"),
            ]:
                rows.append(
                    dict(
                        score="race",
                        age=age,
                        model=model,
                        task=name,
                        ref=ref,
                        n=len(k),
                        rate=truth[k].mean(),
                        estimate=pred[model][:, col].mean(),
                        loss=err[model].mean(),
                        baseline=err[ref].mean(),
                        **ci(err[ref] - err[model]),
                    )
                )
            for scope, allow in dict(
                all=k >= 0, fresh=~t["shot"][k], retreat=t["jretreat"][k], quiet=~t["shot"][k] & ~t["jshot"][k]
            ).items():
                for threshold in [0, 0.05, 0.10, 0.15]:
                    a = k[allow & (pred["full"][:, col] >= threshold)]
                    if len(a) < 20:
                        continue
                    a = a[np.lexsort((t["j"][a], t["tick"][a], r[a]))]
                    ix = a[np.unique(r[a], return_index=True)[1]]
                    if len(ix) < 20:
                        continue
                    hit = truth[ix]
                    rows.append(
                        dict(
                            score="race_call",
                            age=age,
                            task=name,
                            scope=scope,
                            model="full",
                            threshold=threshold,
                            n=len(ix),
                            opportunity=np.unique(r[k[allow]]).size,
                            rate=hit.mean(),
                            estimate=pred["full"][np.searchsorted(k, ix), col].mean(),
                            correct=hit.sum(),
                            false=(~hit).sum(),
                            lead=np.median(first[ix][hit]) / 64 if hit.any() else np.nan,
                            safe=y["safe"][ix].mean(),
                            **bootstrap(d, r[ix])(hit.astype(float)),
                        )
                    )


def run():
    d = development()[0]
    z, t, c, u = assemble()
    x, forms = design(d, z, t, c)
    y = labels(u)
    rows = []
    p = predict(d, t, x, forms, y, rows)
    drills(d, t, c, u, y, p, rows)
    intercept(d, t, x, forms, u, y, rows, p)
    np.savez_compressed(OUT / "keelview-local.npz", **t, **p, **u)
    pd.DataFrame(rows).to_csv(OUT / "keelview.csv", float_format="%.9g", index=False)


if __name__ == "__main__":
    run()
