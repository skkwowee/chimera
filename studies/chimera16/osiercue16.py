"""Osier. Aim switches during a two-shooter exchange.

Fixed primary. On the Laurel pre-damage cohort score each shooter once per
qualifying pair. Compare strict Static to Cue on summed six-class Brier
for the first newly acquired live non-duel enemy at +16, +32 or +64 ticks,
or no unique first target. Initial aim must miss the target by more than
12 degrees. Acquisition needs an open smoke-adjusted ray, at most eight
degrees error, and at least six degrees improvement from orientation alone
using both later positions and poses. Ties at first observation count as
no unique target. All predictors use only information by their landmark.
No claim of intent, awareness or received sound. Development demos only.

Static contains duel, shooter, enemy, ally and team state, movement,
current facing and smoke-adjusted lines. Cue adds recent relative geometry,
the shooter's change in orientation, all-player quarter-second motion
projection from Nyssa, and firearm or step emissions from the last second.
Motion and Sound isolate the two parts. Shifted uses emissions one second
earlier. Wrong reassigns emissions cyclically among eligible enemies.
Reverse negates projected motion. Stale uses earlier history and velocities.
Alternate rotates all additional variables among the eligible enemies. With
a single candidate identity controls are unchanged. Missing step messages
are treated as no observation. A discharge need not target the shooter.

Use Nyssa's choice-set softmax, penalty 100, with a null category. Marked
drops the orientation-gain requirement. Safe requires acquisition and
survival through tick 192. Dealt requires the first hit from this shooter
on that target to occur from acquisition through tick 192. Each secondary
label selects the earliest qualifying observation, breaking ties to null.
Turn rows describe unique primary acquisitions. Rate is survival. Before
and afterward compare the first gun hit on that third enemy to acquisition,
including ties in afterward. Nonworld counts that first hit on or after
acquisition and strictly before the target's first return hit.

Exploratory second landmark at +32 for surviving shooters with known
poses. Logistic C=1/60 predicts own death, gun death from another opponent,
death at least one more second later, or round win. Death windows end at
original +192 or round end if earlier. Duel includes current shooter and
rival state, their geometry and roster. Panel adds current non-duel threat,
range and aligned supporting coverage. Sight and Bearings use third-party
sight or angles separately. Lag and Early use outside geometry at +16 or
0 with the active +32 roster. Permuted rotates alignments among those live
outside opponents, holding ray availability. Past adds prior exposure,
changes of aim, lines and motion. Fire adds the last half-second of gun,
step and damage reports. Follow adds both. Shift reassigns reports among
the current other opponents. Independent binary probabilities need not sum.

Focus nominates the most aligned non-duel enemy with an open line and at
most 20 degrees error at +16. New line means no such ray at tick 0.
Group this same threat by +32 posture and report shooter death and the
held probability then. Broken needs both alive but no open enemy ray,
while Open requires that ray. Face means shooter has an open ray and
aims within eight degrees. Acquired here requires a new Face plus six
degrees of help from shooter orientation since +16. Survival differences
across these observed postures have no causal interpretation.

All fits use training-only standardization clipped to six standard
deviations. Strict excludes tested teams, event and map. Teams permits map
overlap. Whole-series intervals condition on forecasts. Positive gains
reduce Brier, summed over categories for acquisition tasks. Calibration
uses ten bins on occurrence probabilities. Calls at each threshold take the
largest probability at the first qualifying clock per round. Lead measures
elapsed seconds among correct calls and Late counts at least 64 ticks of
lead. All local caches stay anonymous and include separate outcome data.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT
from irokocue16 import logistic
from meranticue16 import prepare
from nyssacue16 import events, geometry, law, poses
from refugeline16 import eye, rays
from scipy.special import expit
from sight16 import TriangleMesh, rtcore_scene
from startcover16 import clouds, obscured
from teakcue16 import stats


def later(z, h):
    path = OUT / "osiercue-rays-local.npz"
    keys = np.c_[z["r"], z["tick"], z["i"], z["j"]]
    if path.exists():
        with np.load(path) as a:
            np.testing.assert_array_equal(a["keys"], keys)
            return a["open"]
    frame = z["frame"].copy()
    frame["seconds"] = frame.seconds + 1
    cloud = clouds(frame)
    x = h[:, 7]
    live = x[..., 5] > 0
    seen = np.zeros((len(x), 10, 10), bool)
    for arena, ix in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        opposite = np.arange(10)[:, None] // 5 != np.arange(10)[None, :] // 5
        u, i, j = np.where(live[ix, :, None] & live[ix, None, :] & opposite)
        r = ix[u]
        a = x[r, i]
        b = x[r, j]
        torso = b[:, :3].copy()
        torso[:, 2] += 45 - 14 * b[:, 11]
        seen[r, i, j] = (rays(scene, a, b) > 0) & ~obscured(cloud, r, eye(a), torso)
        del mesh, scene, tri
    np.savez(path, keys=keys, open=seen)
    return seen


def first(t):
    early = t.min(1)
    single = (t == early[:, None]).sum(1) == 1
    return np.where((early < 999) & single, t.argmin(1), 5)


def read():
    z, c, g, x, y = prepare()
    h = poses(z)
    f = geometry(z, h)
    events(c)
    c["core"] = z["core"][c["pair"]]
    p = c["pair"]
    i = c["i"]
    j = c["j"]
    e = c["enemy"]
    ix = np.arange(len(p))
    current = f["aim"][0, p[:, None], i[:, None], e]
    other = (e != j[:, None]) & (h[p[:, None], 3, e, 5] > 0)
    valid = other & (current > 12)
    u, k = np.where(valid)
    r = p[u]
    a = i[u]
    b = e[u, k]
    c.update(eligible=valid, u=u, w=k, initial=current, other=other)
    oc = later(z, h)
    acquire = np.full_like(e, 999)
    view = acquire.copy()
    marked = acquire.copy()
    old = acquire.copy()
    actor_gain = np.zeros((len(p), 5, 3))
    new_error = np.zeros_like(actor_gain)
    turned = np.zeros_like(actor_gain)
    at_prior = np.zeros((len(p), 3), bool)
    stays = np.zeros((len(p), 3), bool)
    cleared = np.zeros((len(p), 3), bool)
    for col, t in enumerate((16, 32, 64)):
        pos = h[:, 5 + col]
        angles = degrees(pos)
        frozen = pos.copy()
        frozen[..., 3:5] = h[:, 3, :, 3:5]
        before = degrees(frozen)
        line = (f["wall"][6 + col] > 0) & ~f["smoke"][6 + col] if col < 2 else oc
        error = angles[r, a, b]
        gain = before[r, a, b] - error
        gain_on_old = h[:, 3].copy()
        gain_on_old[..., 3:5] = pos[..., 3:5]
        gain0 = current[u, k] - degrees(gain_on_old)[r, a, b]
        live = (pos[r, a, 5] > 0) & (pos[r, b, 5] > 0)
        visible = line[r, a, b] & live
        hit = visible & (error <= 8)
        for arr, m in ((view, visible), (marked, hit), (acquire, hit & (gain >= 6)), (old, hit & (gain0 >= 6))):
            arr[u[m], k[m]] = np.minimum(t, arr[u[m], k[m]])
        actor_gain[u, k, col] = gain
        new_error[u, k, col] = error
        turned[u, k, col] = gain0
        at_prior[:, col] = line[p, i, j]
        stays[:, col] = at_prior[:, col] & (angles[p, i, j] <= 8)
        cleared[:, col] = (pos[p, i, 5] > 0) & (pos[p, j, 5] > 0) & ~line[p, j, i]
    # Discharges and steps emitted through cutoff. Later damage labels only.
    logs = np.load(OUT / "popfire-local.npz")["events"]
    signals = np.full((len(p), 10, 2, 2), 64, int)
    outgoing = np.full((len(p), 10), 999, int)
    received = outgoing.copy()
    for r0, ids in c["frame"].groupby(c["r"]).indices.items():
        lo, hi = np.searchsorted(logs[:, 0], [r0, r0 + 1])
        _, ts, src, dst, gun, kind, hp = logs[lo:hi].T
        hurt = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1) & (kind == 0) & (hp > 0)
        shots = (src >= 0) & (gun == 1) & (kind == 2)
        steps = (src >= 0) & (kind == 3)
        for m in ids:
            dt = ts - c["tick"][m]
            for ch, mask in enumerate((shots, steps)):
                for lag in (0, 1):
                    age = -dt - lag * 64
                    used = mask & (age >= 0) & (age < 64)
                    np.minimum.at(signals[m, :, ch, lag], src[used], age[used])
            sent = hurt & (dt > 0) & (dt <= 192) & (src == i[m])
            recv = hurt & (dt > 0) & (dt <= 192) & (dst == i[m])
            np.minimum.at(outgoing[m], dst[sent], dt[sent])
            np.minimum.at(received[m], src[recv], dt[recv])
    hit = np.where(valid, outgoing[ix[:, None], e], 999)
    safe = np.where(c["lead"][:, None] > 192, acquire, 999)
    dealt = np.where((acquire < 999) & (hit >= acquire), hit, 999)
    c.update(
        out=outgoing,
        received=received,
        signals=signals,
        acquire=acquire,
        marked=marked,
        old=old,
        view=view,
        safe=safe,
        dealt=dealt,
        actor_gain=actor_gain,
        new_error=new_error,
        turned=turned,
        stays=stays,
        cleared=cleared,
        at_prior=at_prior,
    )
    targets = {key: first(c[key]) for key in ("acquire", "safe", "marked", "dealt")}
    print("choices", len(u), "counts", {k: int((v < 5).sum()) for k, v in targets.items()}, flush=True)
    return z, c, f, h, x, y, targets


def assignment(z, c, f, h):
    u = c["u"]
    k = c["w"]
    b = c["enemy"][u, k]
    p = c["pair"][u]
    a = c["i"][u]
    j = c["j"][u]
    n = len(u)
    valid = c["eligible"]
    remap = np.arange(n)
    for size in range(2, 5):
        loc = np.flatnonzero(valid.sum(1)[u] == size).reshape(-1, size)
        remap[loc] = np.roll(loc, 1, axis=1)

    # Actor-specific geometry is measured before and at the discharge.
    def view(t):
        seen = (f["wall"][t] > 0) & ~f["smoke"][t]
        v = seen[p, a, b]
        o = seen[p, b, a]
        err = f["aim"][t, p, a, b]
        other = f["aim"][t, p, b, a]
        near = np.exp(-f["dist"][t, p, a, b] / 800)
        return np.c_[
            v, o, np.exp(-err / 30), np.exp(-other / 10), o * np.exp(-other / 10), near, v * np.exp(-err / 30), v * near
        ]

    def speed(slot, t=3):
        return np.linalg.norm(h[p, t, slot, :2] - h[p, t - 2, slot, :2], axis=1).clip(0, 70)

    def pose(slot):
        x = h[p, 3, slot]
        return np.c_[x[:, 5], x[:, 7], x[:, 8] > 0, x[:, 10], x[:, 11], x[:, 14] > 0, speed(slot)]

    def shooter():
        live = h[p, 3, :, 5] > 0
        mate = live & (np.arange(10) // 5 == a[:, None] // 5)
        return np.c_[
            c["side"][u],
            c["distance"][u],
            c["frame"].seconds.to_numpy()[u],
            mate.sum(1),
            live.sum(1),
            pose(a),
            pose(j),
            c["age"][u, a],
            c["age"][u, j],
            c["exposed"][u],
            c["blocked"][u],
            c["exposed"][u ^ 1],
            c["blocked"][u ^ 1],
            c["escape"][u].any(1),
            c["third"][u],
            c["threat"][u],
            np.exp(-f["aim"][0, p, a, j] / 5),
            np.exp(-f["aim"][0, p, j, a] / 5),
        ]

    now, prior, ancient, forward, reverse, stale = [view(t) for t in range(6)]
    err = c["initial"][u, k]
    gap = f["dist"][0, p, a, b]
    raw_calls = c["signals"][u, b]

    def emissions(lag):
        shot, step = raw_calls[:, :, lag].T
        recent = np.c_[np.exp(-shot / 16), np.exp(-step / 16), shot < 32, step < 32]
        return recent

    def impulse(v):
        return np.c_[v, v[:, :2] * np.exp(-gap[:, None] / 800), v[:, :2] * now[:, 1, None]]

    signals = impulse(emissions(0))
    wrong = impulse(emissions(0)[remap])
    delayed = impulse(emissions(1))

    # Earlier orientation differs from a change of target bearing in world space.
    def rotations(start, end):
        x = h[:, 3].copy()
        x[..., 3:5] = h[:, end, :, 3:5]
        latest = degrees(x)[p, a, b]
        x[..., 3:5] = h[:, start, :, 3:5]
        past = degrees(x)[p, a, b]
        return (past - latest).clip(-50, 50)

    turns = np.c_[rotations(1, 2), rotations(2, 3)]
    vturn = np.c_[rotations(0, 1), rotations(1, 2)]
    motion = np.c_[prior, forward, turns]
    cue = np.c_[motion, signals]
    x = h[p, 3]
    allies = (a[:, None] // 5 == np.arange(10) // 5) & (a[:, None] != np.arange(10)) & (x[..., 5] > 0)
    exposed = (f["wall"][0, p, :, b] > 0) & ~f["smoke"][0, p, :, b]
    cover = np.exp(-f["aim"][0, p, :, b] / 10) * allies * exposed
    base = np.c_[
        shooter(),
        pose(b),
        cover.max(1),
        err,
        err < 30,
        gap,
        now,
        f["wall"][0, p, a, b],
        f["smoke"][0, p, a, b],
        f["smoke"][0, p, b, a],
    ]
    return dict(
        static=base,
        cue=np.c_[base, cue],
        motion=np.c_[base, motion],
        sound=np.c_[base, signals],
        shifted=np.c_[base, motion, delayed],
        wrong=np.c_[base, motion, wrong],
        reverse=np.c_[base, prior, reverse, turns, signals],
        stale=np.c_[base, ancient, stale, vturn, signals],
        alternate=np.c_[base, cue[remap]],
    )


def assign(z, c, models, targets, split):
    u = c["u"]
    w = c["w"]
    n = len(c["r"])
    pred = {}
    for train, held in zip(*z["flags"][split], strict=True):
        train = train.repeat(2)
        held = held.repeat(2)
        fit = train[u]
        test = held[u]
        group = u[fit]
        for name, raw in models.items():
            if split == "teams" and name not in ("static", "cue", "motion", "alternate"):
                continue
            raw = raw.astype(float)
            mu = raw[fit].mean(0)
            sd = raw[fit].std(0)
            x = np.c_[np.ones(len(u)), ((raw - mu) / np.where(sd > 1e-7, sd, 1)).clip(-6, 6)]
            for key, choice in targets.items():
                if key != "acquire" and (split == "teams" or name not in ("static", "cue")):
                    continue
                y = (w[fit] == choice[group]).astype(float)
                assert y.sum() > 0
                coef = law(x[fit], group, y, 100)
                p = pred.setdefault(key, {}).setdefault(name, np.zeros((n, 6)))
                p[held, 5] = 1.0
                p[u[test], w[test]] = np.exp((x[test] @ coef).clip(-40, 40))
                p[held] /= p[held].sum(1, keepdims=True)
    for models in pred.values():
        for p in models.values():
            assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)
            assert (p[:, :5][~c["eligible"]] == 0).all()
    return pred


def interval_events(c):
    """Events available at the second landmark, including +32."""
    log = np.load(OUT / "popfire-local.npz")["events"]
    age = np.zeros((len(c["r"]), 10, 6), float)
    for r, ids in c["frame"].groupby(c["r"]).indices.items():
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, tick, a, b, gun, kind, hp = log[lo:hi].T
        fire = (gun == 1) & (kind == 2) & (a >= 0)
        step = (kind == 3) & (a >= 0)
        injury = (gun == 1) & (kind == 0) & (hp > 0) & (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        for row in ids:
            t = tick - c["tick"][row]
            i = c["i"][row]
            for ch, (flag, slot) in enumerate(
                (
                    (fire, a),
                    (step, a),
                    (injury & (b == i), a),
                    (injury & (a == i), b),
                    (injury & (b != i), a),
                    (injury & (a != i), b),
                )
            ):
                q = flag & (t > 0) & (t <= 32)
                np.maximum.at(age[row, :, ch], slot[q], np.exp((t[q] - 32) / 16))
    return age


def landmark(z, c, f, h):
    p = c["pair"]
    i = c["i"]
    j = c["j"]
    idx = np.arange(len(p))
    x = h[p, 6]
    live = x[..., 5] > 0
    valid = live[idx, i] & (c["lead"] > 32)
    c["landmark"] = valid
    c["rival_live"] = live[idx, j]
    c["lead32"] = c["lead"] - 32
    enemy = c["enemy"]
    mine = c["side"][:, None] == np.arange(10) // 5
    ally = mine & live & (np.arange(10) != i[:, None])
    other = live[idx[:, None], enemy] & (enemy != j[:, None])
    row = idx[:, None]
    # Reassign among other surviving enemies, preserving their joint records.
    alt = enemy.copy()
    for k in range(2, 5):
        sel = other.sum(1) == k
        q = sel[:, None] & other
        alt[q] = np.roll(enemy[q].reshape(-1, k), 1, axis=1).ravel()
    risk = []
    response = []
    state = []
    for k in (0, 6, 7):
        vis = (f["wall"][k] > 0) & ~f["smoke"][k]
        aim = np.exp(-f["aim"][k] / 10)
        seen = vis[p[:, None], enemy, i[:, None]]
        pointed = aim[p[:, None], enemy, i[:, None]]
        look = vis[p[:, None], i[:, None], enemy]
        close = aim[p[:, None], i[:, None], enemy]
        strength = seen * (0.15 + 0.85 * pointed) * other
        face = look * close * other
        risk.append(strength)
        response.append(face)
        state.append(
            np.c_[
                strength.sum(1),
                strength.max(1),
                face.max(1),
                (seen & other).sum(1),
                (look & other).sum(1),
                (pointed * other).max(1),
            ]
        )
        if k == 7:
            c["outside32"] = (seen & other).any(1)
    occupied = live[idx, j]
    own = x[idx, i]
    peer = x[idx, j]
    phase = np.c_[
        c["side"],
        c["frame"].seconds.to_numpy(),
        own[:, 5:8],
        own[:, 8].clip(0, 20),
        own[:, 9:12],
        own[:, 14] > 0,
        (live & mine).sum(1),
        (live & ~mine).sum(1),
        (mine * x[..., 5]).sum(1),
        ((~mine) * x[..., 5]).sum(1),
        (mine * live * x[..., 7]).sum(1),
        ((~mine) * live * x[..., 7]).sum(1),
    ]
    rival = np.c_[
        occupied,
        peer[:, 5],
        peer[:, 7] * occupied,
        peer[:, 14] > 0,
        f["dist"][7, p, i, j],
        f["wall"][7, p, i, j],
        f["wall"][7, p, j, i],
        f["smoke"][7, p, i, j],
        f["smoke"][7, p, j, i],
        aim[p, i, j] * occupied,
        aim[p, j, i] * occupied,
        aim[p, i, j] * vis[p, i, j],
        aim[p, j, i] * vis[p, j, i],
    ]
    near = np.exp(-f["dist"][7, p[:, None], enemy, i[:, None]] / 500) * other
    cover = (ally[:, None, :] * vis[p[:, None], :, enemy] * aim[p[:, None], :, enemy]).max(2) * other
    duel = np.c_[phase, rival]
    detail = np.c_[
        state[2],
        near.max(1),
        (near * risk[2]).max(1),
        cover.max(1),
        (cover * risk[2]).max(1),
        (response[2] * risk[2]).max(1),
    ]
    panel = np.c_[duel, detail]

    # Current roster and duel state stay fixed, shift only outside geometry.
    def detail_at(k, swap_aim=False):
        opened = (f["wall"][k] > 0) & ~f["smoke"][k]
        q = alt if swap_aim else enemy
        aim = np.exp(-f["aim"][k] / 10)
        seen = opened[p[:, None], enemy, i[:, None]] & other
        a = aim[p[:, None], q, i[:, None]] * other
        look = opened[p[:, None], i[:, None], enemy] & other
        b = aim[p[:, None], i[:, None], q] * other
        strength = seen * (0.15 + 0.85 * a)
        face = b * look
        near = np.exp(-f["dist"][k, p[:, None], enemy, i[:, None]] / 500) * other
        help_ = (ally[:, None, :] * opened[p[:, None], :, enemy] * aim[p[:, None], :, q]).max(2) * other
        return np.c_[
            strength.sum(1),
            strength.max(1),
            face.max(1),
            seen.sum(1),
            look.sum(1),
            a.max(1),
            near.max(1),
            (near * strength).max(1),
            help_.max(1),
            (help_ * strength).max(1),
            (face * strength).max(1),
        ]

    np.testing.assert_allclose(detail, detail_at(7))
    seen = vis[p[:, None], enemy, i[:, None]] & other
    front = vis[p[:, None], i[:, None], enemy] & other
    angle = aim[p[:, None], enemy, i[:, None]] * other
    toward = aim[p[:, None], i[:, None], enemy] * other
    sight = np.c_[duel, near.max(1), seen.sum(1), front.sum(1), (near * seen).max(1)]
    bearings = np.c_[duel, near.max(1), angle.max(1), toward.max(1), (near * angle).max(1)]
    recent = interval_events(c)
    inc = recent[row, enemy]
    old_inc = recent[row, alt]
    holder = recent[idx, i]
    opponent = recent[idx, j]
    # Only changes in geometry through the second cutoff.
    post = h[:, 6].copy()
    post[..., 3:5] = h[:, 3, :, 3:5]
    prior = degrees(post)[p[:, None], i[:, None], enemy]
    now = f["aim"][7, p[:, None], i[:, None], enemy]
    gain = ((prior - now) / 30).clip(-1, 1) * other
    current = (now <= 8) & other
    movement = np.linalg.norm(h[p, 6, i, :3] - h[p, 3, i, :3], axis=1)
    historical = np.c_[
        state[0],
        state[1],
        c["exposed"],
        c["blocked"],
        c["at_prior"][:, 0],
        c["cleared"][:, :2],
        c["stays"][:, :2],
        c["distance"],
        c["now"][:, 5],
        movement,
        (c["acquire"].min(1) <= 32),
        (gain * risk[2]).max(1),
        (risk[1] * response[2]).max(1),
        (risk[2] - risk[1]).max(1),
        (current & (gain > 0.2)).sum(1),
    ]

    def sound(q):
        listen = []
        for k in range(6):
            signal = q[:, :, k] * other
            listen.extend([signal.max(1), (signal * risk[2]).max(1), (signal * near).max(1)])
        return np.c_[holder[:, :2], opponent[:, :4], np.stack(listen, 1)]

    fresh = sound(inc)
    shifted = sound(old_inc)
    cues = np.c_[historical, fresh]
    c.update(
        alert=(risk[2].max(1) > 0.25),
        outside_hit=((inc[:, :, 2] > 0) & (enemy != j[:, None])).any(1),
        outside_fire=((inc[:, :, 0] > 0) & other).any(1),
        threatened32=(risk[2].max(1) > 0),
    )
    c["alive_ally"] = ally.sum(1)
    c["turn32"] = c["acquire"].min(1) <= 32
    c["focus32"] = current.any(1)
    models = dict(
        duel=duel,
        panel=panel,
        sight=sight,
        bearings=bearings,
        permuted=np.c_[duel, detail_at(7, True)],
        lag=np.c_[duel, detail_at(6)],
        early=np.c_[duel, detail_at(0)],
        past=np.c_[panel, historical],
        fire=np.c_[panel, fresh],
        follow=np.c_[panel, cues],
        shift=np.c_[panel, historical, shifted],
    )
    labels = dict(
        death=c["lead"] <= 192,
        outside=(c["lead"] <= 192) & (c["who"] != c["j"]) & c["gun"] & (c["who"] >= 0) & (c["who"] // 5 != c["side"]),
        slow=(c["lead"] >= 96) & (c["lead"] <= 192),
        win=c["frame"].win.to_numpy(int) != c["side"],
    )
    return models, labels


def delayed_fit(z, c, models, targets, split):
    pred = {}
    valid = c["landmark"]
    for train, held in zip(*z["flags"][split], strict=True):
        train = train.repeat(2) & valid
        held = held.repeat(2) & valid
        for name, raw in models.items():
            q = raw.astype(float)
            mu = q[train].mean(0)
            sd = q[train].std(0)
            x = np.c_[np.ones(len(q)), ((q - mu) / np.where(sd > 1e-7, sd, 1)).clip(-6, 6)]
            for key, choice in targets.items():
                if (split == "teams" or name in ("lag", "early", "permuted", "bearings", "sight")) and key not in (
                    "death",
                    "outside",
                ):
                    continue
                p = pred.setdefault(key, {}).setdefault(name, np.full(len(q), np.nan))
                coef = logistic(x[train], choice[train], penalty=60.0)
                p[held] = expit(x[held] @ coef)
    for models in pred.values():
        for p in models.values():
            assert np.array_equal(np.isfinite(p), valid)
    return pred


def focus(c, h, f, labels, pred, rows):
    # At +16, nominate the most aligned third enemy currently on a ray.
    p = c["pair"]
    i = c["i"]
    enemy = c["enemy"]
    idx = np.arange(len(i))
    vis = (f["wall"] > 0) & ~f["smoke"]
    angle = f["aim"]
    error = angle[6, p[:, None], enemy, i[:, None]]
    seen = vis[6, p[:, None], enemy, i[:, None]] & c["other"] & (error <= 20)
    sel = np.where(seen, error, 999).argmin(1)
    valid = seen.any(1)
    b = enemy[idx, sel]
    new = ~vis[0, p, b, i]
    covered = vis[6, p, i, b] & (angle[6, p, i, b] <= 8)
    pos = h[:, 6].copy()
    pos[..., 3:5] = h[:, 5, :, 3:5]
    gain = degrees(pos)[p, i, b] - angle[7, p, i, b]
    ready = c["landmark"]
    target = h[p, 6, b, 5] > 0
    broken = ready & target & ~vis[7, p, b, i]
    face = ready & target & vis[7, p, i, b] & (angle[7, p, i, b] <= 8)
    held = ready & target & vis[7, p, b, i]
    late = held & ~face
    reacted = face & ~covered & (gain >= 6)
    active = held & (angle[7, p, b, i] <= 20)
    groups = dict(
        nominated=valid,
        new_line=new,
        early_loss=~ready,
        enemy_gone=ready & ~target,
        broken=broken,
        open=held,
        acquired=reacted,
        off=late,
        face=face,
        still_threat=active,
        open_rotated=active & face,
        open_other=active & ~face,
        fresh_broken=new & broken,
        fresh_held=new & held,
    )
    c.update(nominated=np.where(valid, b, -1), lost=broken & valid, switch=reacted & valid)
    for name, m in groups.items():
        m = m & valid
        if not m.any():
            continue
        predix = m & ready

        def avg(key, sel=predix):
            return pred["death"][key][sel].mean() if sel.any() else np.nan

        rows.append(
            dict(
                task="focus",
                scope=name,
                n=m.sum(),
                series=c["frame"].series[m].nunique(),
                events=labels["death"][m].sum(),
                rate=labels["death"][m].mean(),
                forecast=avg("panel"),
                simple=avg("duel"),
                by_named=((c["who"] == b) & m).sum(),
                won=labels["win"][m].sum(),
                eligible=predix.sum(),
                new_line=(m & new).sum(),
                late=(m & (c["lead"] >= 96) & (c["lead"] <= 192)).sum(),
                hit_named=(m & (c["out"][idx, b] <= 192)).sum(),
                turned=(m & reacted).sum(),
            )
        )


def tactical(c, targets, rows):
    e = c["enemy"]
    idx = np.arange(len(e))
    k = targets["acquire"]
    chosen = e[idx, k.clip(0, 4)]
    gain = c["acquire"].min(1)
    shot = c["signals"][idx, chosen, 0, 0] < 32
    step = c["signals"][idx, chosen, 1, 0] < 32
    face = k < 5
    first = c["out"][idx, chosen]
    incoming = c["received"][idx, chosen]
    alive = c["lead"] > 192
    for name, m in dict(
        any=face,
        at16=face & (gain == 16),
        at32=face & (gain == 32),
        at64=face & (gain == 64),
        fired=face & shot,
        step=face & step,
        quiet=face & ~step & ~shot,
        under_fire=face & (incoming <= gain),
        no_hit_yet=face & (incoming > gain),
    ).items():
        if not m.any():
            continue
        rows.append(
            dict(
                task="turn",
                scope=name,
                n=m.sum(),
                series=c["frame"].series[m].nunique(),
                events=(m & ~alive).sum(),
                rate=alive[m].mean(),
                won=(m & (c["frame"].win.to_numpy() != c["side"])).sum(),
                hit_named=(m & (first <= 192)).sum(),
                before=(m & (first < gain)).sum(),
                afterward=(m & (first >= gain) & (first <= 192)).sum(),
                by_named=(m & (c["who"] == chosen)).sum(),
                hurt_before=(m & (incoming <= gain)).sum(),
                nonworld=(m & (first < 999) & (first >= gain) & (first < incoming)).sum(),
            )
        )


def measure(c, split, targets, pred, labels, hazards, rows):
    n = len(c["r"])
    frame = c["frame"]
    whole = np.ones(n, bool)

    def compare(key, name, ref, m, a, b, observed, mode, truth):
        f = frame.iloc[m]
        part = observed[m]
        y = truth[m]
        if mode == "class":
            before = a[m]
            after = b[m]
            old = 1 - before[:, 5]
            new = 1 - after[:, 5]
            base = ((before - y) ** 2).sum(1)
            score = ((after - y) ** 2).sum(1)
            p0 = (before * y).sum(1)
            p = (after * y).sum(1)
        else:
            old = a[m]
            new = b[m]
            base = (old - part) ** 2
            score = (new - part) ** 2
            p0 = np.where(part, old, 1 - old)
            p = np.where(part, new, 1 - new)

        def ece(v):
            return abs(np.bincount((10 * v).astype(int).clip(0, 9), v - part)).sum() / len(v)

        delta = base - score
        rows.append(
            dict(
                task=key,
                split=split,
                scope="all",
                model=name,
                ref=ref,
                n=m.sum(),
                series=f.series.nunique(),
                rounds=len(np.unique(c["r"][m])),
                events=part.sum(),
                rate=part.mean(),
                forecast=new.mean(),
                base=base.mean(),
                score=score.mean(),
                gain=delta.mean(),
                nll=-np.log(p.clip(1e-10)).mean(),
                old_nll=-np.log(p0.clip(1e-10)).mean(),
                old_ece=ece(old),
                ece=ece(new),
                **stats(f, delta),
            )
        )

    for key, models in pred.items():
        target = targets[key]
        t = np.eye(6)[target]
        tests = [(q, "cue") for q in models if q != "cue"]
        if "sound" in models:
            tests.extend([("static", "sound"), ("static", "motion")])
        for q, name in tests:
            compare(key, name, q, whole, models[q], models[name], target < 5, "class", t)
    for key, models in hazards.items():
        tests = [("duel", "panel"), ("panel", "past"), ("panel", "fire"), ("panel", "follow"), ("shift", "follow")]
        tests.extend([(q, "panel") for q in ["sight", "bearings", "permuted", "early", "lag"] if q in models])
        for q, name in tests:
            compare(key, name, q, c["landmark"], models[q], models[name], labels[key], "binary", labels[key])


def alerts(c, targets, pred, labels, hazards, rows):
    def picks(ids, score):
        order = ids[np.lexsort((c["j"][ids], c["i"][ids], -score[ids], c["tick"][ids], c["r"][ids]))]
        return order[np.unique(c["r"][order], return_index=True)[1]]

    for name in ("static", "sound", "cue"):
        p = pred["acquire"][name][:, :5]
        best = p.max(1)
        for level in (0.10, 0.25):
            ix = picks(np.flatnonzero(best >= level), best)
            if not len(ix):
                continue
            correct = targets["acquire"][ix] == p[ix].argmax(1)
            when = c["acquire"][ix].min(1)[correct]
            rows.append(
                dict(
                    task="switch_call",
                    scope="first",
                    model=name,
                    n=len(ix),
                    threshold=level,
                    events=correct.sum(),
                    rate=correct.mean(),
                    forecast=best[ix].mean(),
                    late=(when >= 64).sum(),
                    lead=np.median(when) / 64 if correct.any() else np.nan,
                    alive=(correct & (c["lead"][ix] > 192)).sum(),
                )
            )
    for key, level in (("death", 0.50), ("outside", 0.30)):
        for name in ("duel", "panel", "lag", "permuted", "fire", "follow"):
            p = hazards[key][name]
            ix = picks(np.flatnonzero(c["landmark"] & (p >= level)), p)
            if not len(ix):
                continue
            correct = labels[key][ix]
            when = c["lead32"][ix][correct]
            rows.append(
                dict(
                    task=key + "_call",
                    scope="first",
                    model=name,
                    n=len(ix),
                    threshold=level,
                    events=correct.sum(),
                    rate=correct.mean(),
                    forecast=p[ix].mean(),
                    late=(when >= 64).sum(),
                    lead=np.median(when) / 64 if correct.any() else np.nan,
                )
            )


def main():
    z, c, f, h, _, _, targets = read()
    models = assignment(z, c, f, h)
    current, labels = landmark(z, c, f, h)
    rows = []
    for split in ("strict", "teams"):
        pred = assign(z, c, models, targets, split)
        hazard = delayed_fit(z, c, current, labels, split)
        measure(c, split, targets, pred, labels, hazard, rows)
        if split == "strict":
            focus(c, h, f, labels, hazard, rows)
            tactical(c, targets, rows)
            alerts(c, targets, pred, labels, hazard, rows)
            save = {
                k: c[k]
                for k in (
                    "r",
                    "tick",
                    "i",
                    "j",
                    "enemy",
                    "eligible",
                    "landmark",
                    "lead",
                    "who",
                    "acquire",
                    "nominated",
                    "lost",
                    "switch",
                    "out",
                    "received",
                )
            }
            save.update(
                {task + "_" + k: v for bank in (pred, hazard) for task, group in bank.items() for k, v in group.items()}
            )
            np.savez(OUT / "osiercue-local.npz", **save)
        data = pd.DataFrame(rows)
        print(
            data[(data.split == split) & (data.ref.isin(["static", "duel", "lag"]))][
                ["task", "ref", "model", "n", "events", "base", "score", "gain", "series_low", "series_high"]
            ].to_string(index=False),
            flush=True,
        )
    data.to_csv(OUT / "osiercue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
