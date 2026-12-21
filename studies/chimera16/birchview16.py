"""Can the injured player reach cover? Development only.

Each Yarn landmark through one second requires living j, possible sight
now or within four prior frames starting at -16 ticks and a quiet helper.
Choose nearest eligible i. Episodes overlap. Local q indexes Yarn, tick
is injury, clock forecast at 64 Hz. Use shared friendly telemetry, public
roster, anonymous cues and sight estimates from nominal field of view,
scope, static rays, smoke and flash. Freeze the closest potential head
or torso to j's gaze in the most recent positive frame. No hidden position
or enemy identity enters a forecast. Sight, hearing, actual targeting,
communication and causal effects cannot be established.

Extend horizontal motion from the latest eight ticks to 4/8/16/24 ticks
with eye height fixed. Cover means both segments to remembered head and
torso blocked. No ballistic or route simulation. Forward and Reverse
flags use 16 ticks. Path_ok checks both paths on three horizontal slices
at speed >=60 units/s. Watch counts living friends with positive clip,
no reload or positive flash field, static access and alignment within
10 degrees to the frozen contact. Readiness is approximate.

Lost is j death in +1..128 ticks or earlier round end. Instant, Early,
Late and Second cover +1..16, +1..32, +33..128, +65..128 respectively.
Trade requires a teammate killing j's opposing killer +1..128 ticks after
j dies and surviving that tick. Unpaid is Lost without Trade. Forecast
these joint events on all eligible clocks. Direct identifies death to
the original attacker retrospectively. Help and Deal require i firing
or dealing opposing gun HP before j dies. Death and trade absent 999.

Held ridge excludes teams, tournament and map. Personal uses friendly
state, motion and direction relative to the frozen location. Body adds
alignment and sight, Wall adds obstruction and State adds surrounding
ring access. Forward adds projected cover vs mirrored, prior or rotated
displacement. Team pools friend margins, Contact adds joint alignment
and access, Assist projects all living friends vs backward, prior or
cyclic substitution. Assigned tests compact cover vs swapped orientation,
stale pose or no obstruction mask. Delay multiplies estimated survival
to 32 ticks by subsequent risk trained excluding early deaths, scoring
every held row. Brier and Clock gains are reference minus model.

Travel requires speed >=60, age<64 and direction disagreement. Toward
means only forward projection reaches cover. First qualifying per injury
or round in scope. Blocked8 requires survival and actual obstruction
eight ticks later to that frozen point. Residual subtracts State.
Matched uses different rounds and distinct injuries without replacement
within map, side, readiness and sight, greedy Euclidean caliper 1.75 on
scaled movement, spacing, age, health, firing and roster. Watch at injury.
Blocked controls require similar alignment with blocked line. Adjusted
subtracts Forward except Travel subtracts State. Series intervals hold
fits and matching fixed. Exploratory with possible imbalance.

First and Warning select earliest threshold call per round then highest
score. A counts hits, B mean estimate, Gain observed minus estimated.
Lead median seconds to death on hits. Half and Second count hits with
>32 and >64 ticks. Budget thresholds chosen retrospectively from held
scores alone. Compare counts and rate differences over equal budgets,
paired on union of rounds. Descriptive contrasts use group means A and B.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from arborview16 import contrast
from bayview16 import fit
from history16 import OUT, development
from refugegrid16 import read
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import AGES, angle, eye, gaze, geometry, torso, unit


def sample(z):
    with np.load(OUT / "yarnview-local.npz") as a:
        t = {k: a[k] for k in ("r", "e", "i", "j", "age", "clock", "tick", "ally_live", "seen", "step32", "loud32")}
    with np.load(OUT / "zephyrview-rays-local.npz") as a:
        ep = a["ep"]
        vis = a["visible"]
    e, i, j, age = (t[k] for k in ("e", "i", "j", "age"))
    n = AGES.searchsorted(age)
    m = ep.searchsorted(e)
    assert np.all(e == ep[m])
    prior = np.stack([vis[(n - a).clip(min=0), m, j].any(1) & (n >= a) for a in range(5)])
    eligible = t["ally_live"] & prior.any(0)
    p = np.flatnonzero(eligible)
    a = z["off"].searchsorted(age[p])
    gap = np.linalg.norm(z["x"][e[p], a, i[p], :3] - z["x"][e[p], a, j[p], :3], axis=1)
    order = np.lexsort((i[p], gap, age[p], e[p]))
    x = p[order]
    unique = np.r_[True, np.diff(e[x] * 100 + age[x]) != 0]
    q = x[unique]
    n = n[q]
    m = m[q]
    t = {k: v[q] for k, v in t.items()}
    t["helper_seen"] = t.pop("seen")
    t.pop("ally_live")
    t.update(q=q, gap=gap[order[unique]], seen=prior[0, q], memory=8 * prior[:, q].argmax(0), was_seen=prior[1, q])
    e, i, j, age = (t[k] for k in ("e", "i", "j", "age"))
    look = n - t["memory"] // 8
    gx, g, at = geometry(z, e, j, look, vis[look, m, j])
    assert (g >= 0).all()
    target = z["x"][e, z["off"].searchsorted(AGES[look]), g]
    assert (target[:, 5] > 0).all()
    t["anchor"] = torso(target)
    t["anchor_head"] = eye(target)
    t["shared"] = t["seen"] & vis[n, m, i, g]
    t["prior_same"] = vis[n - 1, m, j, g]
    t["history"] = np.stack([vis[(n - a).clip(min=0), m, j, g] & (n >= a) for a in range(5)]).cumprod(0).sum(0)
    # If the helper could also see that target, their sight is available.
    t["helper_lock"] = vis[n, m, i, g]
    with np.load(OUT / "wakeview-signals-local.npz") as a:
        np.testing.assert_array_equal(a["ep"], ep)
        shot = a["shots"]
        sound = a["sound"]
    t["active"] = shot[m, j, n + 1] > 0
    t["shots"] = shot[m, j, n + 1]
    t["earlier"] = shot[m, j, n] > 0
    t["steps"] = sound[m, j, 0, n + 1]
    t["loud"] = sound[m, j, 1, n + 1]
    t["step32_j"] = sum(sound[m, j, 0, n + 1 - k].astype(int) for k in range(4))
    t["loud32_j"] = sum(sound[m, j, 1, n + 1 - k].astype(int) for k in range(4))
    t["m"] = m
    return t, gx, at


def actors(z, t):
    age, j, i, e = (t[k] for k in ("age", "j", "i", "e"))

    def pose(dt):
        return z["x"][e, z["off"].searchsorted(age + dt)]

    now, prev, earlier = (pose(a) for a in (0, -8, -16))
    a = np.arange(len(e))
    return now[a, j], prev[a, j], earlier[a, j], now[a, i], prev[a, i], now, prev


def horizontal(v):
    y = v.copy()
    y[:, 2] = 0
    return y


def cast(d, t, z, at):
    now, prev, old, helper, _, _, _ = actors(z, t)
    loc = eye(now)
    delta = horizontal(loc - eye(prev))
    stale = horizontal(eye(prev) - eye(old))
    t["hp"] = now[:, 5]
    t["speed"] = np.linalg.norm(delta, axis=1) * 8
    t["xyz"] = loc
    t["velocity"] = delta * 8
    left = delta[:, [1, 0, 2]] * np.array([1, -1, 1])
    # Frozen stationary observations only. No forecasted enemy pose.
    rays = [eye(at), loc, eye(prev), eye(old), eye(helper)]
    for step in [delta, -delta, stale, left, -left]:
        rays.extend(loc + step * f for f in [0.5, 1, 2, 3])
    for k in range(8):
        dirn = np.array([np.cos(k * np.pi / 4), np.sin(k * np.pi / 4), 0])
        rays.extend(loc + dirn * f for f in [16, 48])
    probes = np.stack(rays, axis=1).astype("f")
    path = OUT / "birchview-rays-local.npz"
    if path.exists():
        with np.load(path) as f:
            for key in ("q", "anchor", "anchor_head", "velocity", "xyz"):
                np.testing.assert_array_equal(t[key], f[key])
            vals = f["vals"]
    else:
        vals = np.zeros((*probes.shape[:2], 2), bool)
        for name, ix in d.iloc[t["r"]].groupby("map").indices.items():
            tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
            scene = rtcore_scene.EmbreeScene()
            mesh = TriangleMesh(scene, tri)
            a = probes[ix].reshape(-1, 3)
            for k, point in enumerate(("anchor", "anchor_head")):
                b = np.repeat(t[point][ix], probes.shape[1], axis=0)
                vals[ix, :, k] = clear(scene, a, b).reshape(len(ix), -1)
            del mesh, scene, tri
        np.savez_compressed(path, vals=vals, **{k: t[k] for k in ("q", "anchor", "anchor_head", "velocity", "xyz")})
    assert vals[:, 0].any(1).all()
    blocked = ~vals.any(2)
    t.update(
        cover=blocked[:, 1],
        forward=blocked[:, 7],
        reverse=blocked[:, 11],
        past=blocked[:, 2],
        distance=np.linalg.norm(t["anchor"] - loc, axis=1),
    )
    assert not (t["cover"] & t["seen"]).any()
    return vals


def outcomes(d, z, t):
    r, i, j, age, clock, e = (t[k] for k in ("r", "i", "j", "age", "clock", "e"))
    with np.load(OUT / "valeview-events-local.npz") as a:
        d0 = a["death"][t["m"], j] - age
        shot = a["fire"][t["m"], i] - age
        hit = a["outgoing"][t["m"], i] - age
    assert (d0 > 0).all()
    raw = np.load(OUT / "popfire-local.npz")["events"]
    events = raw[(raw[:, 5] == 1) & (raw[:, 3] >= 0)]
    key = events[:, 0] * 10 + events[:, 3]
    assert len(np.unique(key)) == len(events)
    # Unique slots per development round. Kills after death must also
    # come from a different teammate still alive at the second kill.
    dead = np.full((len(d), 10), 10**8)
    killer = np.full((len(d), 10), -1)
    dead[events[:, 0], events[:, 3]] = events[:, 1]
    killer[events[:, 0], events[:, 3]] = events[:, 2]
    lag = dead[r, j] - clock
    np.testing.assert_array_equal(np.minimum(lag, 129), np.minimum(d0, 129))
    lost = (lag > 0) & (lag <= 128)
    who = killer[r, j]
    enemy = (who >= 0) & (who // 5 != j // 5)
    subsequent = dead[r, who]
    reply = killer[r, who]
    dt = subsequent - dead[r, j]
    trade = (
        lost
        & enemy
        & (dt > 0)
        & (dt <= 128)
        & (reply >= 0)
        & (reply != j)
        & (reply // 5 == j // 5)
        & (dead[r, reply] > subsequent)
    )
    delay = np.where(lost, lag, 999)
    direct = lost & enemy & (who == z["i"][e])
    t.update(jdeath=delay, trade_ticks=np.where(trade, dt, 999), full=z["remaining"][e] >= age + 128)
    # First subsequent shot and opposing gun HP supplied by the selected
    # helper; no attribution to a specific target for these.
    return dict(
        lost=lost,
        instant=lost & (lag <= 16),
        early=lost & (lag <= 32),
        late=lost & (lag > 32),
        second=lost & (lag > 64),
        trade=trade,
        unpaid=lost & ~trade,
        late_unpaid=lost & ~trade & (lag > 32),
        helper_trade=trade & (reply == i),
        direct=direct,
        help=(shot <= 128) & (shot < lag),
        deal=(hit <= 128) & (hit < lag),
        win=d.win.to_numpy()[r] == (j < 5),
    )


def design(z, t, gx, v):
    now, prev, old, helper, prior, team, before = actors(z, t)
    n = len(now)

    def speed(p, q):
        return np.linalg.norm(p[:, :2] - q[:, :2], axis=1) / 32

    def gear(p):
        return np.c_[p[:, 5:8] / [100, 100, 5000], p[:, 8].clip(0, 30) / 30, p[:, 8] > 0, p[:, 9:12], p[:, 14] > 0]

    def yaw(p, q):
        return angle(gaze(p), gaze(q))

    def motion(p, q):
        d = horizontal(eye(p) - eye(q))
        rel = unit(t["anchor"] - eye(p))
        speed0 = speed(p, q)
        turn = yaw(p, q)
        return np.c_[
            speed0,
            speed0**2,
            speed0 < 0.18,
            speed0 > 0.7,
            turn / 90,
            turn < 3,
            turn > 30,
            (d * rel).sum(1) / 32,
            (d * gaze(p)).sum(1) / 32,
            (p[:, 2] - q[:, 2]) / 32,
        ]

    ally = t["j"][:, None] // 5 == np.arange(10) // 5
    live = team[:, :, 5] > 0
    change = (before[:, :, 5] > 0) & ~live
    stable = ~change.any(1)
    hp = t["hp"]
    x = hp / 100
    t.update(
        stable=stable, unchanged=(hp == prev[:, 5]), ready=(now[:, 8] > 0) & (now[:, 9] == 0), flash=now[:, 14] > 0
    )
    t["turn"] = yaw(now, prev)
    t["scope"] = now[:, 10] > 0
    life = (team[:, :, 5] * ally).sum(1) / 100
    count = (ally & live).sum(1)
    opp = (~ally & live).sum(1)
    t["friends"] = count
    t["foes"] = opp
    w = t["age"] / 64
    age = np.c_[w, w * w, w == 0, w <= 0.25, t["j"] < 5, (t["clock"] - z["start"][t["e"]]) / 6400, now[:, 13]]
    roster = np.c_[
        life, count, opp, (ally & change).sum(1), (~ally & change).sum(1), stable, count - opp, (count - opp) ** 2
    ]
    gear0 = np.c_[
        gear(now),
        gear(helper),
        x * x,
        x < 0.3,
        x < 0.6,
        t["ready"],
        prev[:, 5] / 100,
        t["unchanged"],
        z["dmg"][t["e"]] / 100,
    ]
    own = np.c_[
        t["active"],
        t["shots"],
        t["earlier"],
        t["steps"],
        t["loud"],
        t["step32_j"],
        t["loud32_j"],
        motion(now, prev),
        motion(prev, old),
        speed(now, prev) - speed(prev, old),
    ]
    helper_gap = np.exp(-t["gap"] / 500)
    mate = np.c_[
        t["gap"] / 1200,
        helper_gap,
        t["helper_seen"],
        t["step32"],
        t["loud32"],
        speed(helper, prior),
        yaw(helper, prior) / 90,
    ]
    no = np.c_[np.ones(n), age, roster, gear0, own, mate]
    toward = t["anchor"] - eye(now)
    err = angle(gaze(now), toward)
    hint = angle(gaze(helper), t["anchor"] - eye(helper))
    seen = t["seen"]
    speech = np.c_[
        t["memory"] / 32,
        t["history"] / 5,
        t["prior_same"],
        t["was_seen"],
        t["shared"],
        t["helper_lock"],
        np.exp(-hint / 12),
        hint / 180,
        seen,
        seen * x,
        seen * t["active"],
        seen * t["speed"] / 250,
        gx,
        err / 180,
        np.exp(-err / 8),
    ]
    compact = np.c_[no, speech]
    blocked = ~v.any(2)
    cover = t["cover"]
    shelter = np.c_[
        cover, v[:, 1], blocked[:, 2:5], cover * x, cover * t["active"], cover * helper_gap, cover * t["memory"] / 32
    ]
    ring = blocked[:, 25:].reshape(n, 8, 2)
    adjacent = np.c_[ring.mean(1), ring.any(1), ring.all(1), ring[:, :, 0] & ring[:, :, 1]]
    state = np.c_[compact, shelter, adjacent]

    def project(offset):
        m = blocked[:, offset : offset + 4]
        pnl = (~v[:, offset : offset + 4]).sum(2) / 2
        return np.c_[
            m,
            pnl,
            m * seen[:, None],
            m * x[:, None],
            m * cover[:, None],
            m * t["active"][:, None],
            m * helper_gap[:, None],
        ]

    forms = dict(
        personal=np.arange(no.shape[1]),
        body=np.arange(compact.shape[1]),
        wall=np.arange(compact.shape[1] + shelter.shape[1]),
        state=np.arange(state.shape[1]),
    )
    mats = [state]
    for key, k in [("forward", 5), ("mirror", 9), ("lag", 13), ("left", 17), ("right", 21)]:
        x0 = project(k)
        a = sum(mat.shape[1] for mat in mats)
        forms[key] = np.r_[forms["state"], a : a + x0.shape[1]]
        mats.append(x0)
    return np.column_stack(mats), forms


def roles(d, z, t):
    # Test whether any living teammate can cover the observed line.
    # This includes teammates already firing, unlike the selected i.
    now, prev, _, _, _, team, prior = actors(z, t)
    n = len(now)
    j, i, r = t["j"], t["i"], t["r"]
    ally = (j[:, None] // 5 == np.arange(10) // 5) & (team[:, :, 5] > 0) & (np.arange(10) != j[:, None])
    a, h = np.where(ally)
    by = team[a, h]
    then = prior[a, h]
    earlier = z["x"][t["e"][a], z["off"].searchsorted(t["age"][a] - 16), h]
    # Alternate friend on the same team with fallback to self.
    alt = ((h[:, None] + np.arange(1, 6)) % 5) + 5 * (h[:, None] // 5)
    other = alt[np.arange(len(h)), ally[a[:, None], alt].argmax(1)]
    peer = team[a, other]
    path = OUT / "birchview-partner-local.npz"
    loc = eye(by)
    last = eye(then)
    delta = horizontal(loc - last)
    old = horizontal(last - eye(earlier))
    swap = horizontal(eye(peer) - eye(prior[a, other]))
    if path.exists():
        with np.load(path) as f:
            for key in ("q", "anchor", "anchor_head"):
                np.testing.assert_array_equal(t[key], f[key])
            np.testing.assert_array_equal(h, f["h"])
            v = f["v"]
    else:
        pts = np.stack(
            [
                loc,
                last,
                loc + delta,
                loc + 2 * delta,
                loc - delta,
                loc - 2 * delta,
                loc + old,
                loc + 2 * old,
                loc + swap,
                loc + 2 * swap,
            ],
            axis=1,
        )
        v = np.zeros(pts.shape[:2], bool)
        for name, ix in d.iloc[r[a]].groupby("map").indices.items():
            tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
            scene = rtcore_scene.EmbreeScene()
            mesh = TriangleMesh(scene, tri)
            for key in ("anchor", "anchor_head"):
                start = pts[ix].reshape(-1, 3)
                end = np.repeat(t[key][a[ix]], pts.shape[1], axis=0)
                v[ix] |= clear(scene, start, end).reshape(len(ix), -1)
            del mesh, scene, tri
        np.savez_compressed(path, h=h, v=v, **{k: t[k] for k in ("q", "anchor", "anchor_head")})
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        fire = f["shots"][t["m"][a], h, AGES.searchsorted(t["age"][a]) + 1] > 0
    # Friend angles to a stationary estimate. Do not assume the friend
    # has seen that player or that their shot was directed there.
    vec = t["anchor"][a] - loc
    focus = np.minimum(angle(gaze(by), vec), angle(gaze(by), t["anchor_head"][a] - loc))
    alignment = np.exp(-focus / 10)
    near = np.exp(-np.linalg.norm(loc - eye(now)[a], axis=1) / 600)
    ready = (by[:, 8] > 0) & (by[:, 9] == 0) & (by[:, 14] <= 0)
    reach = np.exp(-np.linalg.norm(vec, axis=1) / 1000)

    def pool(x):
        out = np.zeros((n, 10))
        out[a, h] = x
        return out

    def best(x):
        return pool(x).max(1)

    def num(x):
        return np.bincount(a, weights=x, minlength=n)

    margin = np.c_[
        num(fire),
        num(ready),
        best(near),
        best(reach),
        best(alignment),
        best(near * alignment),
        num(focus < 10),
        best(ready * alignment),
        best(fire * alignment),
        num(near),
    ]

    def combine(line, aim, mask):
        return np.c_[
            num(line),
            best(line * near),
            best(line * reach),
            best(line * aim),
            num(line & (aim > 0.35)),
            num(line & mask),
            best(line * aim * mask),
            best(line * aim * fire),
            num(line & fire),
            best(line * near * mask * aim),
        ]

    current = combine(v[:, 0], alignment, ready)
    historical = combine(v[:, 1], alignment, ready)
    wrong = combine(v[:, 0], pool(alignment)[a, other], pool(ready)[a, other] > 0)
    t.update(
        open_friends=num(v[:, 0]),
        watch=num(v[:, 0] & ready & (focus < 10)),
        other_watch=num(v[:, 0] & ready & (focus < 10) & (h != i[a])),
        watching_i=pool(v[:, 0] & ready & (focus < 10))[np.arange(n), i] > 0,
    )
    # Best candidate from friendly geometry only. No role chosen by outcome.
    observing = v[:, 0] & ready & (focus < 10)
    choose = pool(observing * alignment).argmax(1)
    t["watch_slot"] = np.where(t["watch"] > 0, choose, -1)
    t["watch_error"] = np.where(t["watch"] > 0, pool(focus)[np.arange(n), choose], -1)
    gap = np.sqrt(((loc - eye(now)[a]) ** 2).sum(1))
    t["near_friend"] = np.minimum.reduceat(gap, np.r_[0, np.flatnonzero(np.diff(a)) + 1])
    t["blocked_watch"] = num(~v[:, 0] & ready & (focus < 10))
    t["open_ready"] = num(v[:, 0] & ready)
    t["open_wide"] = num(v[:, 0] & ready & (focus < 25))
    t["friend_fire"] = num(fire)
    t["nearest_angle"] = np.minimum.reduceat(np.where(ready, focus, 180), np.r_[0, np.flatnonzero(np.diff(a)) + 1])

    def duty(line, align, kit):
        return np.c_[
            best(align * kit * line),
            best(align * line),
            best(near * align * kit * line),
            num(align * line * kit),
            num(line & kit & (align > np.exp(-1))) > 0,
        ]

    past_focus = np.minimum(angle(gaze(then), t["anchor"][a] - last), angle(gaze(then), t["anchor_head"][a] - last))
    prior_kit = (then[:, 8] > 0) & (then[:, 9] == 0) & (then[:, 14] <= 0)
    bits = dict(team=margin, contact=current, former=historical, other=wrong)
    bits.update(
        assigned=duty(v[:, 0], alignment, ready),
        subbed=duty(v[:, 0], pool(alignment)[a, other], pool(ready)[a, other] > 0),
        stale=duty(v[:, 1], np.exp(-past_focus / 10), prior_kit),
        aim=duty(np.ones(len(h), bool), alignment, ready),
    )
    for label, k in [("assist", 2), ("backward", 4), ("prior", 6), ("substitute", 8)]:
        q1 = v[:, k]
        q2 = v[:, k + 1]
        bits[label] = np.c_[
            combine(q1, alignment, ready),
            combine(q2, alignment, ready),
            num(q2 & ~v[:, 0]),
            best(q2 * ~v[:, 0] * alignment),
        ]
    return bits


def delayed(d, t, x, forms, y):
    # Second-stage denominator excludes early deaths in training only.
    # Held forecasts always score the original risk set. Early round
    # endings without death count as no later death, not censoring.
    from exactbridge16 import partners

    r = t["r"]
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, code = np.unique(group, return_inverse=True, return_index=True)
    blocks = [np.flatnonzero(code == j) for j in range(len(ix))]
    splits = list(partners(d, r[ix], 0, "both", True))
    choices = ("body", "forward", "assist")
    y0 = np.c_[y["early"], y["late"], y["late_unpaid"]].astype(float)
    answer = {}
    for key in choices:
        m = x[:, forms[key]]
        result = np.zeros((len(m), 5))
        for stage, keep in enumerate([np.ones(len(m), bool), ~y["early"]]):
            selected = [k[keep[k]] for k in blocks]
            gram = np.stack([m[k].T @ m[k] for k in selected])
            target = np.stack([m[k].T @ y0[k, stage:] for k in selected])
            reg = np.eye(m.shape[1]) * 20
            reg[0, 0] = 0
            for train, test in splits:
                sample = np.concatenate([blocks[k] for k in np.flatnonzero(test)])
                beta = np.linalg.solve(gram[train].sum(0) + reg, target[train].sum(0))
                result[sample, slice(0, 3) if stage == 0 else slice(3, 5)] = (m[sample] @ beta).clip(0, 1)
        early, direct, raw, conditional, survivor = result.T
        answer[key] = dict(late=(1 - early) * conditional, late_unpaid=(1 - early) * survivor)
    return answer


def timing(d, t, y, p, rows):
    for name in ("late", "late_unpaid"):
        for form in ("body", "forward", "assist"):
            v = p["delay_" + form][name]
            for ref in [form, "delay_body"] if form != "body" else [form]:
                for scope, s in [
                    ("all", np.arange(len(v))),
                    ("impact", np.flatnonzero(t["age"] == 0)),
                    ("round", choose(t, t["age"] >= 0, "round")),
                ]:
                    boot = bootstrap(d, t["r"][s])
                    a = (v[s] - y[name][s]) ** 2
                    b = (p[ref][name][s] - y[name][s]) ** 2
                    rows.append(
                        dict(
                            test="clock",
                            scope=scope,
                            model="delay_" + form,
                            ref=ref,
                            label=name,
                            n=len(s),
                            rate=y[name][s].mean(),
                            a=a.mean(),
                            b=b.mean(),
                            **boot(b - a),
                        )
                    )
            for key in (form, "delay_" + form):
                pred = p[key][name]
                for cut in (0.18, 0.22):
                    q = choose(t, pred >= cut, "round", pred)
                    if len(q) < 5:
                        continue
                    boot = bootstrap(d, t["r"][q])
                    obs = y[name][q]
                    lead = t["jdeath"][q]
                    rows.append(
                        dict(
                            test="warning",
                            scope=str(cut),
                            model=key,
                            label=name,
                            n=len(q),
                            a=obs.sum(),
                            b=pred[q].mean(),
                            rate=obs.mean(),
                            lead=np.median(lead[obs]) / 64 if obs.any() else np.nan,
                            early=y["early"][q].sum(),
                            second=(obs & (lead > 64)).sum(),
                            **boot(obs - pred[q]),
                        )
                    )


def feasibility(d, t):
    # Sensitivity only. Exclude 250 ms continuations intersecting map
    # walls on the eye, chest or lower torso path. Test both orientations
    # identically. This does not simulate collision boxes or navigation.
    path = OUT / "birchview-path-local.npz"
    if path.exists():
        with np.load(path) as f:
            for key in ("q", "xyz", "velocity"):
                np.testing.assert_array_equal(t[key], f[key])
            forward, reverse = f["ok"]
    else:
        ok = np.ones((2, len(t["r"])), bool)
        eligible = np.flatnonzero(t["speed"] >= 60)
        for name, ix in d.iloc[t["r"][eligible]].groupby("map").indices.items():
            q = eligible[ix]
            tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
            scene = rtcore_scene.EmbreeScene()
            mesh = TriangleMesh(scene, tri)
            for depth in (0, 16, 32):
                source = t["xyz"][q].copy()
                source[:, 2] -= depth
                for k, sign in enumerate((1, -1)):
                    ok[k, q] &= clear(scene, source, source + sign * t["velocity"][q] / 4)
            del mesh, scene, tri
        np.savez_compressed(path, ok=ok, **{k: t[k] for k in ("q", "xyz", "velocity")})
        forward, reverse = ok
    t["path_ok"] = (t["speed"] >= 60) & forward & reverse


def budgets(d, t, y, p, rows):
    # Equal volume diagnostic. Estimate cutoffs retrospectively from held
    # scores, without using labels. No deployment interpretation.
    for name in ("late", "late_unpaid"):
        for base in ("body", "forward", "assist"):
            for budget in (500, 900):
                picks = []
                for model in ("delay_" + base, base):
                    pred = p[model][name]
                    r = t["r"]
                    peak = np.zeros(len(d))
                    np.maximum.at(peak, r, pred)
                    threshold = np.sort(peak)[-budget]
                    q = choose(t, pred >= threshold, "round", pred)
                    assert len(q) == budget
                    picks.append(q)
                r = t["r"]
                rounds = np.union1d(r[picks[0]], r[picks[1]])
                for label in (name, "early", "second"):
                    a, b = [np.bincount(r[q], weights=y[label][q], minlength=len(d))[rounds] for q in picks]
                    # Round-level difference projected onto equal-volume
                    # calls with the same set of rounds held fixed.
                    z = bootstrap(d, rounds)((a - b) * len(rounds) / budget)
                    rows.append(
                        dict(
                            test="budget",
                            scope=name + "_" + str(budget),
                            model="delay_" + base,
                            ref=base,
                            label=label,
                            n=budget,
                            a=a.sum(),
                            b=b.sum(),
                            **z,
                        )
                    )


def train():
    d = development()[0]
    z = read()
    t, gx, at = sample(z)
    rays = cast(d, t, z, at)
    feasibility(d, t)
    x, forms = design(z, t, gx, rays)
    # Preserve movement scores for direct comparison to partner coverage.
    a = roles(d, z, t)
    parents = {
        "team": "forward",
        "contact": "team",
        "former": "team",
        "other": "team",
        "assist": "contact",
        "backward": "contact",
        "prior": "contact",
        "substitute": "contact",
    }
    parents.update({k: "forward" for k in ("assigned", "subbed", "stale", "aim")})
    for name, v in a.items():
        forms[name] = np.r_[forms[parents[name]], x.shape[1] : x.shape[1] + v.shape[1]]
        x = np.c_[x, v]
    assert np.isfinite(x).all()
    y = outcomes(d, z, t)
    scores = fit(d, t["r"], x, np.column_stack(list(y.values())), forms)
    p = {key: dict(zip(y, score.T, strict=True)) for key, score in scores.items()}
    p.update({"delay_" + k: v for k, v in delayed(d, t, x, forms, y).items()})
    keys = dict(p="forward", base="state", mirror="mirror", old="lag", contact="contact", assist="assist")
    keys["watch_p"] = "assigned"
    keys.update(delay="delay_assist", delay_body="delay_body", delay_forward="delay_forward")
    np.savez_compressed(
        OUT / "birchview-write-local.npz",
        **t,
        **y,
        **{a + "_" + k: v for a, b in keys.items() for k, v in p[b].items()},
    )
    (OUT / "birchview-write-local.npz").replace(OUT / "birchview-local.npz")
    return d, t, y, p


def choose(t, mask, unit, score=None):
    k = np.flatnonzero(mask)
    if unit == "all":
        return k
    group = t["e"] if unit == "episode" else t["r"]
    if score is None:
        score = np.zeros(len(mask))
    order = np.lexsort((t["e"][k], t["i"][k], -score[k], t["clock"][k], group[k]))
    u = k[order]
    return u[np.r_[True, np.diff(group[u]) != 0]]


def metrics(d, t, y, p, rows):
    all_cases = t["r"] >= 0
    at = t["age"] == 0
    moving = t["speed"] >= 60
    # Broadest advantage estimates first, with displacement and
    # role specificity controls. All fits use the same training risk set.
    checks = [
        ("body", "personal"),
        ("wall", "body"),
        ("state", "wall"),
        ("forward", "state"),
        ("forward", "mirror"),
        ("forward", "lag"),
        ("forward", "left"),
        ("forward", "right"),
        ("team", "forward"),
        ("contact", "team"),
        ("contact", "former"),
        ("contact", "other"),
        ("assist", "contact"),
        ("assist", "backward"),
        ("assist", "prior"),
        ("assist", "substitute"),
        ("assist", "forward"),
        ("assigned", "forward"),
        ("assigned", "subbed"),
        ("assigned", "stale"),
        ("assigned", "aim"),
    ]
    for scope, mask, grouping in [
        ("all", all_cases, "all"),
        ("impact", at, "all"),
        ("round", all_cases, "round"),
        ("stable", t["stable"] & t["unchanged"] & moving, "episode"),
        ("emerging", t["cover"] & moving, "episode"),
        ("visible", t["seen"] & moving, "episode"),
    ]:
        q = choose(t, mask, grouping)
        boot = bootstrap(d, t["r"][q])
        for model, ref in checks:
            if scope in ("visible", "emerging", "stable") and model not in ("forward", "assist"):
                continue
            names = (
                ("lost", "late", "instant", "win")
                if model in ("body", "wall", "state", "forward")
                else ("trade", "unpaid", "lost", "win")
            )
            for name in names:
                v = y[name][q]
                a = (p[model][name][q] - v) ** 2
                b = (p[ref][name][q] - v) ** 2
                rows.append(
                    dict(
                        test="brier",
                        scope=scope,
                        model=model,
                        ref=ref,
                        label=name,
                        n=len(q),
                        rate=v.mean(),
                        a=a.mean(),
                        b=b.mean(),
                        **boot(b - a),
                    )
                )


def transitions(d, t):
    # Replay-only labels for actual exposure 8 ticks later, freezing
    # the point visible at the original forecast. Competing deaths and
    # early endings cannot count as a successful move in either direction.
    path = OUT / "birchview-transition-local.npz"
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(t["q"], f["q"])
            return f["live"], f["blocked"]
    z = read()
    age = t["age"] + 8
    # Only ages through 56 have the exact next 8-tick pose.
    ix = z["off"].searchsorted(age)
    ok = z["off"][ix] == age
    pos = z["x"][t["e"], ix, t["j"]]
    live = ok & (z["remaining"][t["e"]] > age) & (pos[:, 5] > 0)
    visible = np.zeros(len(live), bool)
    idx = np.flatnonzero(live)
    loc = eye(pos)
    for name, sel in d.iloc[t["r"][idx]].groupby("map").indices.items():
        sub = idx[sel]
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for k in ("anchor", "anchor_head"):
            visible[sub] |= clear(scene, loc[sub], t[k][sub])
        del mesh, scene, tri
    blocked = live & ~visible
    np.savez_compressed(path, q=t["q"], live=live, blocked=blocked)
    return live, blocked


def movement(d, t, y, p, rows):
    live, occluded = transitions(d, t)
    f = t["forward"]
    b = t["reverse"]
    active = (f != b) & (t["speed"] >= 60) & (t["age"] < 64)
    outcomes = dict(**y, blocked8=occluded, clear8=live & ~occluded, live8=live)
    for scope, mask in [
        ("seen", t["seen"]),
        ("impact", t["age"] == 0),
        ("moving", np.ones(len(f), bool)),
        ("path", t["seen"] & t["path_ok"]),
        ("path_impact", t["seen"] & t["path_ok"] & (t["age"] == 0)),
        ("stranded", ~t["seen"] & ~t["cover"]),
        ("already", t["cover"]),
        ("steady", t["stable"] & t["unchanged"] & t["seen"]),
        ("round", t["seen"]),
    ]:
        k = choose(t, active & mask, "round" if scope == "round" else "episode")
        est = contrast(d, t["r"][k], f[k])
        for name in ("lost", "instant", "late", "trade", "unpaid", "win", "blocked8", "clear8", "live8"):
            val = outcomes[name][k]
            rows.append(dict(test="travel", scope=scope, model="toward", ref="away", label=name, **est(val)))
            if name in ("lost", "instant", "win"):
                rows.append(
                    dict(
                        test="residual",
                        scope=scope,
                        model="toward",
                        ref="away",
                        label=name,
                        **est(val - p["state"][name][k]),
                    )
                )


def calls(d, t, y, p, rows):
    # First threshold crossing, no selection using future labels.
    for name, cuts in [("lost", [0.6, 0.75]), ("trade", [0.15, 0.25]), ("late", [0.18, 0.22]), ("unpaid", [0.5, 0.6])]:
        for model in ("forward", "state", "assist", "mirror"):
            pred = p[model][name]
            for cut in cuts:
                q = choose(t, pred >= cut, "round", pred)
                if not len(q):
                    continue
                v = y[name][q]
                boot = bootstrap(d, t["r"][q])
                lead = t["jdeath"][q]
                rows.append(
                    dict(
                        test="first",
                        scope=str(cut),
                        model=model,
                        label=name,
                        n=len(q),
                        a=v.sum(),
                        b=pred[q].mean(),
                        rate=v.mean(),
                        lead=np.median(lead[v]) / 64 if v.any() else np.nan,
                        half=(v & (lead > 32)).sum(),
                        second=(v & (lead > 64)).sum(),
                        **boot(v - pred[q]),
                    )
                )


def matched(d, t, y, p, rows):
    from scipy.spatial import cKDTree

    watch = t["watch"] > 0
    z = t["age"] == 0
    moving = t["seen"] & (t["forward"] != t["reverse"]) & (t["speed"] >= 60) & (t["age"] < 64)
    arena = pd.factorize(d["map"].to_numpy()[t["r"]])[0]
    ready = t["ready"]
    features = np.c_[
        t["hp"] / 60,
        t["speed"] / 160,
        t["distance"].clip(max=2500) / 1000,
        t["turn"].clip(max=60) / 40,
        t["friends"] / 2,
        t["foes"] / 2,
        t["near_friend"].clip(max=1400) / 600,
        t["gap"].clip(max=1400) / 700,
        t["active"] * 0.7,
        t["friend_fire"].clip(max=1) * 0.6,
        t["age"] / 32,
        t["unchanged"] * 0.5,
    ]
    fields = np.c_[arena, t["j"] < 5, ready, t["seen"]]
    for scope, elig, flag in [
        ("watch", z, watch),
        ("blocked", z & (watch | (t["blocked_watch"] > 0)), watch),
        ("quiet", z & (t["friend_fire"] == 0), watch),
        ("travel", moving, t["forward"]),
        ("travel_path", moving & t["path_ok"], t["forward"]),
    ]:
        ref = "state" if scope.startswith("travel") else "forward"
        adj = features if scope != "blocked" else np.c_[features, t["nearest_angle"] / 10]
        u = choose(t, elig, "episode")
        v = u[flag[u]]
        w = u[~flag[u]]
        grid = np.c_[10 * fields, adj]
        distances, pair = cKDTree(grid[w]).query(grid[v], k=12, distance_upper_bound=1.75)
        ix, col = np.where(np.isfinite(distances))
        l, r = v[ix], w[pair[ix, col]]
        used = set()
        a, b = [], []
        for k in np.argsort(distances[ix, col], kind="stable"):
            if l[k] in used or r[k] in used or t["r"][l[k]] == t["r"][r[k]]:
                continue
            a.append(l[k])
            b.append(r[k])
            used.update((l[k], r[k]))
        assert np.array_equal(fields[a], fields[b])
        q = np.r_[a, b]
        est = contrast(d, t["r"][q], flag[q])
        for name in ("lost", "instant", "late", "unpaid", "trade", "helper_trade", "win"):
            obs = y[name][q]
            rows.append(dict(test="matched", scope=scope, model="yes", ref="no", label=name, **est(obs)))
            rows.append(
                dict(test="adjusted", scope=scope, model="yes", ref="no", label=name, **est(obs - p[ref][name][q]))
            )
    for scope, eligible in [
        ("impact", z),
        ("clear", z & t["seen"]),
        ("quiet", z & ~t["helper_seen"]),
        ("blocked", z & (watch | (t["blocked_watch"] > 0))),
        ("no_shots", z & (t["friend_fire"] == 0)),
    ]:
        q = choose(t, eligible, "episode")
        est = contrast(d, t["r"][q], watch[q])
        for name, value in y.items():
            rows.append(dict(test="watch", scope=scope, model="ready", ref="rest", label=name, **est(value[q])))


def main():
    d, t, y, p = train()
    rows = []
    metrics(d, t, y, p, rows)
    movement(d, t, y, p, rows)
    calls(d, t, y, p, rows)
    timing(d, t, y, p, rows)
    matched(d, t, y, p, rows)
    budgets(d, t, y, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "birchview.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
