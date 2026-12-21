"""First post-death review of trade opportunities. Development only.

Refugegrid fresh injury to j, who dies to opposing firearm damage in
0..55 ticks. Score first strictly later 8-tick grid point. The opposing
killer and at least one helper must remain alive by public death records.
Require consistent roster, poses and continuing round through landmark.
Overlapping rounds allowed. Rows in the local file are living helpers i
grouped by injury e. Public roster and friendly telemetry assumed. Last
living sample of j uses tick -1 for immediate death or prior grid sample.

Marker is last friendly eye. Aim freezes the closest estimated head or
torso contact near j's crosshair (torso coordinates) or projects 600
units down their gaze if none. Cover uses static map rays. Estimated
sight checks nominal field of view, scope, obstructions, smoke and flash.
No unseen target locations or identities enter forecasts. Sound proxies
use other players' step messages within 1100 units and firearm events
within 2000, interpolating only through cutoff. Discard bins with any
friendly emitter in range. No perception, intention or causation assumed.

Trade requires i to kill the killer by firearm and live through that
tick, through death+128. Late requires >32 ticks after the forecast.
Other denotes killer killing i. Fire delay covers next 128 ticks.
Missing 999. Round win uses victim side. First calls take earliest
threshold crossing per round then highest score. A is hits, B forecast,
gain observed minus predicted. Half and Second count hits over 32/64
ticks. Silent also requires no personal shot for last 24 and next 32.
Lead is median seconds on hits.

Ridge holds out teams, map and event. Direct scores capped at unit mass
per label per death. Joint sums Brier over living roles and none. Event
uses any trade. Role fixes reference event mass. Correct ranks within
actual trades involving multiple options, fractional ties. Full extends
resources with sights, last marker, shared line, movement and projected
access in 8, 16 or 32 ticks, anonymous sound. Mirror reverses movement,
Lag uses previous increment, Swapped substitutes cyclic peer. Prior and
Peer shift sound in time or to a teammate. Factor predicts occurrence
and conditional identity separately. Delay splits off early killer death
in training. Pick fits conditional softmax on training trades only, keeps
Full event mass. Positive score gains favor model over reference.

Update at +16 refits on still living helpers and killer, holding target
endpoint fixed. Age 56 excluded for missing +72 grid. Reaction measures
turn >=10 degrees toward frozen aim or advance >20 units while alive.
Within contrasts average discordant helper means equally across deaths.
Line requires quiet and unseen with static line blocked. Opening checks
that same point 16 ticks later with death or round ending as failure.
Pair matches closest absolute gap difference within death. Audit uses
killer identity only retrospectively. Win residuals subtract held pooled
forecasts. Series intervals hold fits fixed. Exploratory contrasts.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from arborview16 import contrast
from bayview16 import fit
from history16 import OUT, development
from perception16 import frame
from recoverfield16 import rays
from refugegrid16 import read
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import angle, eye, gaze, torso, unit


def events(d, z):
    ev = np.load(OUT / "popfire-local.npz")["events"]
    dead = ev[(ev[:, 5] == 1) & (ev[:, 3] >= 0)]
    assert len(np.unique(dead[:, 0] * 10 + dead[:, 3])) == len(dead)
    rows, v = dead[:, [0, 3]].T
    fall = np.full((len(d), 10), 10**8)
    killer = np.full_like(fall, -1)
    gun = np.zeros_like(fall, bool)
    fall[rows, v] = dead[:, 1]
    killer[rows, v] = dead[:, 2]
    gun[rows, v] = dead[:, 4] > 0
    return ev, fall, killer, gun


def cohort(z, ev, fall, killer, gun):
    r, tick, j = [z[k] for k in ("r", "tick", "j")]
    k = killer[r, j]
    dt = fall[r, j] - tick
    age = (1 + dt // 8) * 8
    clock = tick + age
    death = fall[r, j]
    valid = (dt >= 0) & (dt < 56) & gun[r, j] & (k >= 0) & (k // 5 != j // 5)
    eligible = valid & (fall[r, k] > clock) & (z["remaining"] > age)
    e = np.flatnonzero(eligible)
    assert len(np.unique(r[e] * 10 + j[e])) == len(e)
    dying = np.where(dt == 0, -1, age - 8)
    offsets = np.column_stack([age[e] - 16, age[e] - 8, age[e], dying[e]])
    indices = z["off"].searchsorted(offsets)
    np.testing.assert_array_equal(z["off"][indices], offsets)
    pose = z["x"][e[:, None], indices]
    present = (np.abs(pose).sum((2, 3)) > 0).all(1)
    ar = np.arange(len(e))
    assert (pose[ar, 2, j[e], 5] == 0).all()
    present &= pose[ar, 3, j[e], 5] > 0
    live = fall[r[e]] > clock[e, None]
    ok = (live == (pose[:, 2, :, 5] > 0)).all(1)
    live &= j[e, None] // 5 == np.arange(10) // 5
    keep = present & ok & live.any(1)
    a, i = np.where(live[keep])
    print("candidate deaths, eligible, valid, helper count", valid.sum(), eligible.sum(), keep.sum(), len(a))
    e = e[keep]
    t = dict(e=e, r=r[e], j=j[e], death=death[e], clock=clock[e], tick=tick[e], age=age[e])
    return t, a, i, pose[keep], offsets[keep]


def sight(d, z, t, x, offsets):
    path = OUT / "cedarview-view-local.npz"
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(f["e"], t["e"])
            return f["vis"]
    n = len(x)
    r = t["r"]
    # Unique last-living sample only needed for immediate lethal injuries.
    a, b = np.where((offsets[:, 3:4] != offsets[:, 1:2]) | (np.arange(4) < 3))
    xx = x[a, b]
    sec = (t["tick"][a] + offsets[a, b] - z["start"][t["e"][a]]) / 64
    wall, smoke = rays(d.iloc[r[a]].reset_index(drop=True), xx, sec)
    slots = np.arange(10) // 5
    shown = frame(xx, xx[:, :, 10] > 0)[1] & wall & ~smoke & (slots[:, None] != slots) & (xx[:, :, 14, None] <= 0)
    vis = np.zeros((n, 4, 10, 10), bool)
    vis[a, b] = shown
    same = offsets[:, 3] == offsets[:, 1]
    vis[same, 3] = vis[same, 1]
    np.savez_compressed(path, vis=vis, e=t["e"])
    return vis


def run():
    d = development()[0]
    z = read()
    ev, fall, killer, gun = events(d, z)
    t, a, i, x, offsets = cohort(z, ev, fall, killer, gun)
    vis = sight(d, z, t, x, offsets)
    return d, z, ev, fall, killer, gun, t, a, i, x, vis


def cues(z, t, ev):
    path = OUT / "cedarview-cues-local.npz"
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(t["e"], f["e"])
            return f["shot"], f["heard"], f["fire"], f["hit"]
    r, clock, e = (t[k] for k in ("r", "clock", "e"))
    length = len(e)
    fire = np.full((length, 10), 999)
    hit = fire.copy()
    shot = np.zeros((length, 10, 3), int)
    heard = np.zeros((length, 10, 2, 3), bool)
    player = np.arange(10)
    offset = z["off"]
    start, end = np.searchsorted(ev[:, 0], [r, r + 1])
    for k, (u, v) in enumerate(zip(start, end, strict=True)):
        _, when, who, recipient, weapon, kind, hp = ev[u:v].T
        tick = when - clock[k]
        discharge = (kind == 2) & (who >= 0) & (weapon == 1)
        damage = (kind == 0) & (who >= 0) & (recipient >= 0) & (weapon == 1) & (hp > 0) & (who // 5 != recipient // 5)
        later = (tick > 0) & (tick <= 128)
        for out, flag in [(fire, discharge), (hit, damage)]:
            use = flag & later
            np.minimum.at(out[k], who[use], tick[use])
        recent = (tick <= 0) & (tick > -24)
        mask = discharge & recent
        np.add.at(shot[k], (who[mask], -tick[mask] // 8), 1)
        mask = recent & (discharge | ((kind == 3) & (who >= 0)))
        if not mask.any():
            continue
        source = who[mask]
        dt = tick[mask] + t["age"][k]
        right = offset.searchsorted(dt)
        left = right - 1
        assert (offset[right] <= t["age"][k]).all()
        frac = ((dt - offset[left]) / (offset[right] - offset[left]))[:, None, None]
        pose = z["x"][e[k]]
        pos = (1 - frac) * pose[left, :, :3] + frac * pose[right, :, :3]
        dist = np.linalg.norm(pos - pos[np.arange(len(dt)), source, None], axis=2)
        loud = discharge[mask]
        close = (source[:, None] != player) & (dist <= np.where(loud, 2000, 1100)[:, None])
        side = source[:, None] // 5 == player // 5
        code = player[None, :] * 6 + loud[:, None] * 3 + (-tick[mask, None] // 8)
        total = np.bincount(code[close], minlength=60)
        own = np.bincount(code[close & side], minlength=60)
        heard[k] = ((total > 0) & (own == 0)).reshape(10, 2, 3)
    np.savez_compressed(path, e=e, shot=shot, heard=heard, fire=fire, hit=hit)
    return shot, heard, fire, hit


def closest(pose, mask, slot):
    row = np.arange(len(slot))
    p = pose[row, slot]
    k, foe = np.where(mask)
    contact = pose[k, foe]
    delta = torso(contact) - eye(p[k])
    err = np.minimum(angle(gaze(p[k]), delta), angle(gaze(p[k]), eye(contact) - eye(p[k])))
    dist = np.linalg.norm(delta, axis=1)
    order = np.lexsort((dist, err, k))
    u, use = np.unique(k[order], return_index=True)
    q = order[use]
    chosen = np.full(len(p), -1)
    target = np.zeros_like(p)
    chosen[u] = foe[q]
    target[u] = contact[q]
    parts = np.zeros((len(p), 7))
    parts[u] = np.c_[
        mask[u].sum(1) / 5,
        err[q] / 90,
        err[q] < 5,
        np.exp(-err[q] / 8),
        np.exp(-dist[q] / 800),
        np.exp(-dist[q] * np.sin(np.deg2rad(err[q])) / 24),
        err[q] < 15,
    ]
    return chosen, target, parts


def map_probes(d, t, p, prev, old, peer):
    path = OUT / "cedarview-ray-local.npz"
    if path.exists():
        with np.load(path) as f:
            for k in ("e", "i", "aim"):
                np.testing.assert_array_equal(t[k], f[k])
            return f["lines"]
    loc = eye(p)
    move = loc - eye(prev)
    lag = eye(prev) - eye(old)
    points = [loc, eye(prev), eye(old)]
    for delta in [move, -move, lag, move[peer]]:
        diff = delta.copy()
        diff[:, 2] = 0
        points.extend([loc + diff, loc + diff * 2, loc + diff * 4])
    source = np.stack(points, axis=1)
    markers = [t["marker"], t["marker"] - [0, 0, 18], t["aim"], t["head"]]
    values = np.zeros((*source.shape[:2], 2), bool)
    for name, ix in d.iloc[t["r"]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for b, mark in enumerate(markers):
            a = source[ix].reshape(-1, 3)
            end = np.repeat(mark[ix], source.shape[1], axis=0)
            values[ix, :, b // 2] |= clear(scene, a, end).reshape(len(ix), -1)
        del mesh, scene, tri
    np.savez_compressed(path, lines=values, **{k: t[k] for k in ("e", "i", "aim")})
    return values


def design(d, t, a, i, x, v, shots, heard):
    z = {k: val[a] for k, val in t.items()}
    j = t["j"]
    g = np.arange(len(j))
    p = x[a, 2, i]
    prev = x[a, 1, i]
    old = x[a, 0, i]
    mate = x[g, 3, j]
    enemy, observed, ally = closest(x[:, 3], v[g, 3, j], j)
    marker = eye(mate)
    known = enemy >= 0
    anchor = np.where(known[:, None], torso(observed), np.zeros_like(marker))
    aim = np.where(known[:, None], anchor, marker + gaze(mate) * 600)
    head = np.where(known[:, None], eye(observed), aim)
    z.update(i=i, marker=marker[a], known=known[a], anchor=anchor[a], aim=aim[a], head=head[a])
    last = a == np.roll(a, -1)
    start = np.searchsorted(a, a)
    peer = np.where(last, np.arange(len(a)) + 1, start)
    assert (a[peer] == a).all()
    line = map_probes(d, z, p, prev, old, peer)
    count = np.bincount(a)

    def pool(arr):
        return np.bincount(a, weights=arr)[a]

    def norm(y):
        return np.linalg.norm(y, axis=1)

    gap = norm(eye(p) - z["marker"])
    see = v[a, 2, i]
    current, _, view = closest(x[a, 2], see, i)
    earlier, _, past = closest(x[a, 1], v[a, 1, i], i)
    related = (enemy[a] >= 0) & see[np.arange(len(i)), enemy[a]]
    same = (current >= 0) & (current == enemy[a])
    prior = (current >= 0) & (current == earlier)
    recent = shots[a, i, 0]
    pulse = heard[a, i]
    ready = (p[:, 8] > 0) & (p[:, 9] == 0) & (p[:, 14] <= 0)
    speed = norm((p - prev)[:, :2]) * 8
    active = recent > 0
    firing = shots[a, i]
    seen = see.any(1)
    z.update(
        gap=gap,
        hp=p[:, 5],
        speed=speed,
        ready=ready,
        active=active,
        shots=recent,
        steps=pulse[:, 0, 0],
        loud=pulse[:, 1, 0],
        seen=seen,
        prev_seen=v[a, 1, i].any(1),
        shared=related,
        same=same,
        prior=prior,
        wall=line[:, 0, 1],
        forward=line[:, 4, 1],
        mirror=line[:, 7, 1],
        flash=p[:, 14] > 0,
        allies=count[a],
        quiet=~firing.any(1),
    )
    toward = z["aim"] - eye(p)
    angle0 = angle(gaze(p), toward)
    angle1 = angle(gaze(prev), toward)
    angle2 = angle(gaze(old), toward)
    z["turn"] = angle(gaze(p), gaze(prev))
    z["gain"] = angle1 - angle0
    z["error"] = angle0
    # Public living opponents as a count only.
    alive = x[:, 2, :, 5] > 0
    side = np.arange(10) // 5 == j[:, None] // 5
    opp = (alive & ~side).sum(1)[a]
    z["foes"] = opp
    own = p[:, 5] / 100
    close = np.exp(-gap / 500)
    resources = np.c_[
        own,
        p[:, 6] / 100,
        p[:, 7] / 5000,
        p[:, 8].clip(0, 30) / 30,
        p[:, 9:12],
        ready,
        z["flash"],
        prev[:, 5] > p[:, 5],
        speed / 250,
    ]
    state = np.c_[
        np.ones(len(i)),
        i < 5,
        count[a],
        opp,
        count[a] - opp,
        p[:, 13],
        (z["clock"] - z["death"]) / 8,
        z["age"] / 64,
        resources,
        pool(own),
        pool(p[:, 7]) / 5000,
        pool(ready),
        pool(active),
        gap / 1200,
        close,
        close * ready,
    ]

    def play(k):
        m = firing[:, k]
        return np.c_[m, m > 0, m * seen, m * close, m * ready]

    kit = np.c_[state, play(0), play(1), play(2)]
    glance = np.c_[view, past, seen, prior, z["prev_seen"], seen * ready, close * seen, pool(seen)]
    marker_only = np.c_[line[:, :3, 0], angle(gaze(p), z["marker"] - eye(p)) / 180, angle(gaze(p), gaze(mate)[a]) / 180]
    cue = np.c_[
        ally[a],
        known[a],
        line[:, :3, 1],
        angle0 / 180,
        np.exp(-angle0 / 12),
        np.exp(-norm(toward) / 1000),
        related,
        same,
        related * ready,
        same * view[:, 3],
        same * active,
        pool(related),
    ]

    def movement(p0, p1, p2, ang):
        step = p0[:, :3] - p1[:, :3]
        dist = norm(step)
        gain = ang - angle0
        return np.c_[
            angle(gaze(p0), gaze(p1)) / 60,
            dist / 32,
            (step * unit(toward)).sum(1) / 32,
            (step * unit(z["marker"] - eye(p))).sum(1) / 32,
            (step * gaze(p)).sum(1) / 32,
            dist < 3,
            (dist - norm(p1[:, :3] - p2[:, :3])) / 32,
            gain / 60,
            gain > 6,
            gain < -6,
            gain * seen / 60,
        ]

    move = movement(p, prev, old, angle1)
    stale = movement(prev, old, old, angle0 + angle2 - angle1)
    wrong = move[peer]

    def travel(k):
        lanes = line[:, k : k + 3, 1]
        return np.c_[
            line[:, k : k + 3, 0],
            lanes,
            lanes * ready[:, None],
            lanes * known[a, None],
            lanes * np.exp(-angle0[:, None] / 10),
        ]

    def sound(x):
        foot, loud = x.T
        return np.c_[
            foot,
            loud,
            foot * close,
            loud * close,
            foot * seen,
            loud * seen,
            x * (z["gain"][:, None] / 30),
            x * (z["turn"][:, None] / 30),
            x * (speed[:, None] / 250),
        ]

    heard_pool = np.c_[pool(pulse[:, 0, 0]), pool(pulse[:, 1, 0]), pulse.sum(2)]
    forms = {"basic": np.arange(state.shape[1]), "kit": np.arange(kit.shape[1])}
    mats = [kit]

    def add(key, parent, b):
        k = sum(y.shape[1] for y in mats)
        forms[key] = np.r_[forms[parent], k : k + b.shape[1]]
        mats.append(b)

    add("view", "kit", glance)
    add("marker", "view", marker_only)
    add("team", "marker", cue)
    add("move", "team", move)
    add("stale", "team", stale)
    add("wrong", "team", wrong)
    add("forward", "move", travel(3))
    add("reverse", "move", travel(6))
    add("lag", "move", travel(9))
    add("swapped", "move", travel(12))
    add("total", "forward", heard_pool)
    add("full", "total", sound(pulse[:, :, 0]))
    add("prior", "total", sound(pulse[:, :, 1]))
    add("peer", "total", sound(pulse[peer, :, 0]))
    return z, np.column_stack(mats), forms


def labels(d, fall, killer, gun, t, fire, hit, a, i):
    r, j, death, clock = (t[k] for k in ("r", "j", "death", "clock"))
    src = killer[r, j]
    when = fall[r, src]
    guy = killer[r, src]
    assert np.all(when > clock)
    limit = death + 128
    live = (guy >= 0) & (fall[r, guy] > when)
    valid = live & (when <= limit) & gun[r, src] & (guy // 5 == j // 5)
    named = valid[a] & (guy[a] == i)
    np.testing.assert_array_equal(np.bincount(a, weights=named), valid)
    wait = np.where(named, when[a] - clock[a], 999)
    lost = fall[r[a], i]
    repeat = (lost <= limit[a]) & (killer[r[a], i] == src[a]) & gun[r[a], i]
    after = fire[a, i]
    outgoing = hit[a, i]
    ally_win = d.win.to_numpy()[r] == (j < 5)
    return dict(
        trade=named,
        early=named & (wait <= 32),
        late=named & (wait > 32),
        other=repeat,
        hit=outgoing <= limit[a] - clock[a],
        dead=lost <= limit[a],
        won=ally_win[a],
        fire=after,
        wait=wait,
        selfdeath=np.where(lost <= limit[a], lost - clock[a], 999),
    ), when - clock


def prepare():
    d, z, ev, fall, killer, gun, t, a, i, x, vis = run()
    shots, heard, fire, hit = cues(z, t, ev)
    u, mat, forms = design(d, t, a, i, x, vis, shots, heard)
    labels0, wait = labels(d, fall, killer, gun, t, fire, hit, a, i)
    return d, t, u, mat, forms, a, labels0, wait


def grouped(a, v):
    return np.bincount(a, weights=v)


def normalize(a, v):
    s = grouped(a, v)
    return np.divide(v, s[a], out=1 / np.bincount(a)[a], where=s[a] > 1e-10)


def group_model(d, t, x, forms, a, y, wait):
    from exactbridge16 import partners

    r = t["r"]
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, code = np.unique(group, return_inverse=True, return_index=True)
    splits = list(partners(d, r[ix], 0, "both", True))
    np.testing.assert_array_equal(sum(test.astype(int) for _, test in splits), np.ones(len(ix)))
    # Build pooled state from current and historical telemetry. Two
    # separate estimators for occurrence and conditional identity.
    keys = ("trade", "late", "early")
    events = np.column_stack([grouped(a, y[k]) for k in keys])
    death = wait <= 32
    team = np.c_[events, death, grouped(a, y["won"]) / np.bincount(a)]
    actor = np.column_stack([y[k] for k in keys])
    starts = np.r_[0, np.flatnonzero(np.diff(a)) + 1]

    def totals(x0):
        return np.c_[np.maximum.reduceat(x0, starts, axis=0), np.minimum.reduceat(x0, starts, axis=0)[:, 1:]]

    pooled = totals(x[:, forms["full"]])

    # Conditional roles are fit only on training events. No label-based
    # filtering or post-event attributes at forecast time.
    def conditional(x0, z, mask, group_code):
        train_blocks = [np.flatnonzero((group_code == s) & mask) for s in range(len(ix))]
        stat = np.stack([x0[k].T @ x0[k] for k in train_blocks])
        target = np.stack([x0[k].T @ z[k] for k in train_blocks])
        pred = np.zeros(z.shape)
        reg = np.eye(x0.shape[1]) * 20
        reg[0, 0] = 0
        for tr, te in splits:
            beta = np.linalg.solve(stat[tr].sum(0) + reg, target[tr].sum(0))
            test = te[group_code]
            pred[test] = (x0[test] @ beta).clip(0, 1)
        return pred

    all_r = np.ones(len(r), bool)
    event = conditional(pooled, team, all_r, code)
    surv = conditional(pooled, events[:, 1:2], ~death, code).ravel()
    overall = event[:, 0]
    delay = (1 - event[:, 3]) * surv
    role = conditional(x[:, forms["full"]], actor, events[a, 0] > 0, code[a])
    out = dict(win=event[a, -1], occurrence=overall[a], delay=delay[a])
    for k, name in enumerate(keys):
        mass = normalize(a, role[:, k])
        out[name] = event[a, k] * mass
        if name == "late":
            out["stage"] = delay[a] * mass
    return out


def choice_model(d, t, u, x, forms, a, y, p):
    # Conditional choice, trained exclusively on realized training trades.
    # Keep full event probability fixed when scoring held forecasts.
    from exactbridge16 import partners
    from scipy.optimize import minimize
    from scipy.special import softmax

    r = t["r"]
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, code = np.unique(group, return_inverse=True, return_index=True)
    splits = list(partners(d, r[ix], 0, "both", True))
    truth = y["trade"].astype(float)
    has = (grouped(a, truth) > 0) & (np.bincount(a) > 1)
    length = len(t["r"])
    starts = np.searchsorted(a, np.arange(length))
    order = np.arange(len(a)) - starts[a]
    output = {}
    for key in ("basic", "team", "forward", "full"):
        features = x[:, forms[key]]
        low = np.minimum.reduceat(features, starts, axis=0)
        high = np.maximum.reduceat(features, starts, axis=0)
        varying = np.any(high > low, axis=0)
        features = features[:, varying]
        scores = np.full(len(truth), np.nan)
        for train, test in splits:
            k = np.flatnonzero(has & train[code])
            selected = np.flatnonzero(has[a] & train[code[a]])
            other = test[code[a]]
            j = k.searchsorted(a[selected])
            slot = order[selected]
            base = np.full((len(k), 4), -np.inf)
            X = features[selected]
            target = truth[selected]
            xty = X.T @ target

            def loss(w, X=X, base=base, j=j, slot=slot, target=target, xty=xty):
                score = X @ w
                base[j, slot] = score
                prob = softmax(base, axis=1)[j, slot]
                value = -np.log(prob[target > 0].clip(min=1e-100)).sum() + 10 * np.dot(w, w)
                grad = X.T @ prob - xty + 20 * w
                return value, grad

            beta = minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 60})
            assert beta.success
            scores[other] = features[other] @ beta.x
        assert np.isfinite(scores).all()
        role = normalize(a, np.exp(scores - np.maximum.reduceat(scores, starts)[a]))
        output["pick_" + key] = {name: grouped(a, p["full"][name])[a] * role for name in ("trade", "late")}
    return output


def forecasts(d, t, u, x, forms, a, y, wait):
    targets = ("trade", "late", "early", "other", "hit", "dead", "won")
    probs = fit(d, u["r"], x, np.column_stack([y[k] for k in targets]), forms)
    p = {}
    for model, v in probs.items():
        arm = dict(zip(targets, v.T, strict=True))
        for k in ("trade", "early", "late"):
            arm[k] = arm[k] / np.maximum(1, grouped(a, arm[k])[a])
        p[model] = arm
    tactical = group_model(d, t, x, forms, a, y, wait)
    p["factor"] = tactical
    p["delay"] = dict(late=tactical["stage"], trade=tactical["trade"])
    p.update(choice_model(d, t, u, x, forms, a, y, p))
    archive = {k: v for k, v in y.items() if k != "won"}
    archive.update(win=y["won"], p_win=tactical["win"])
    for prefix, name in [
        ("p", "full"),
        ("base", "team"),
        ("mirror", "reverse"),
        ("plain", "basic"),
        ("factor", "factor"),
        ("delay", "delay"),
        ("pick", "pick_full"),
        ("pick_team", "pick_team"),
    ]:
        archive.update(
            {prefix + "_" + k: v for k, v in p[name].items() if k in ("trade", "late", "other", "dead", "hit", "early")}
        )
    np.savez_compressed(OUT / "cedarview-write-local.npz", **u, **archive)
    (OUT / "cedarview-write-local.npz").replace(OUT / "cedarview-local.npz")
    return p


def first(r, clock, score):
    k = np.lexsort((np.arange(len(r)), -score, clock, r))
    return k[np.r_[True, np.diff(r[k]) != 0]]


def biggest(a, score):
    k = np.lexsort((np.arange(len(a)), -score, a))
    return k[np.r_[True, np.diff(a[k]) != 0]]


def evaluate(d, t, u, a, y, p, rows, stage="initial"):
    groups = len(t["r"])
    all_ids = np.arange(groups)
    scopes = {"all": all_ids, "round": first(t["r"], t["clock"], np.zeros(groups))}
    if stage == "initial":
        scopes.update(
            quiet=all_ids[grouped(a, ~u["quiet"]) == 0],
            blind=all_ids[grouped(a, u["seen"]) == 0],
            multi=all_ids[grouped(a, np.ones(len(a))) >= 2],
        )
        checks = [
            ("view", "basic"),
            ("marker", "view"),
            ("team", "marker"),
            ("move", "team"),
            ("move", "wrong"),
            ("forward", "move"),
            ("forward", "reverse"),
            ("forward", "lag"),
            ("forward", "swapped"),
            ("total", "forward"),
            ("full", "total"),
            ("full", "prior"),
            ("full", "peer"),
            ("full", "basic"),
            ("full", "team"),
            ("factor", "full"),
            ("delay", "full"),
        ]
    else:
        checks = [
            ("current", "freeze"),
            ("aim", "current"),
            ("motion", "aim"),
            ("motion", "old"),
            ("motion", "peer"),
            ("actual", "freeze"),
            ("actual", "motion"),
        ]
    if stage == "initial":
        checks.extend(
            [
                ("pick_full", "full"),
                ("pick_full", "pick_team"),
                ("pick_full", "pick_forward"),
                ("pick_team", "pick_basic"),
            ]
        )
    for name in ("trade", "late"):
        truth = y[name].astype(float)
        occ = grouped(a, truth)
        target = np.flatnonzero(truth)
        for scope, k in scopes.items():
            boot = bootstrap(d, t["r"][k])
            for model, ref in checks:
                if model == "delay" and name != "late":
                    continue
                if scope not in ("all", "round") and model not in ("forward", "full", "actual"):
                    continue
                v, b = p[model][name], p[ref][name]

                def score(x, occ=occ, truth=truth, b=b):
                    mass = grouped(a, x)
                    event = (mass - occ) ** 2
                    joint = event + grouped(a, (x - truth) ** 2)
                    fixed = grouped(a, (normalize(a, x) * grouped(a, b)[a] - truth) ** 2)
                    return dict(joint=joint, event=event, role=fixed)

                one, two = score(v), score(b)
                for key in one:
                    if key != "joint" and scope != "all":
                        continue
                    x0, x1 = one[key][k], two[key][k]
                    rows.append(
                        dict(
                            test=stage + "_" + key,
                            scope=scope,
                            model=model,
                            ref=ref,
                            label=name,
                            n=len(k),
                            rate=occ[k].mean(),
                            a=x0.mean(),
                            b=x1.mean(),
                            **boot(x1 - x0),
                        )
                    )
        multi = np.bincount(a)[a[target]] > 1
        base_model = "team" if stage == "initial" else "freeze"
        picks = {k: v[name] for k, v in p.items()}
        picks["nearest"] = -u["gap"]
        picks["chance"] = np.zeros(len(a))

        def top(score, target=target):
            high = np.maximum.reduceat(score, np.r_[0, np.flatnonzero(np.diff(a)) + 1])
            best = score == high[a]
            return best[target] / grouped(a, best)[a[target]]

        for key, s in picks.items():
            if key not in (
                "nearest",
                "chance",
                "full",
                "basic",
                "team",
                "forward",
                "freeze",
                "actual",
                "motion",
                "factor",
                "pick_basic",
                "pick_team",
                "pick_forward",
                "pick_full",
            ):
                continue
            x0 = top(s)[multi]
            x1 = top(picks[base_model])[multi]
            boot = bootstrap(d, u["r"][target[multi]])
            rows.append(
                dict(
                    test=stage + "_correct",
                    scope="multi",
                    model=key,
                    ref=base_model,
                    label=name,
                    n=len(x0),
                    a=x0.mean(),
                    b=x1.mean(),
                    **boot(x0 - x1),
                )
            )


def calls(d, u, y, p, rows):
    for name, cuts in [("trade", (0.2, 0.3, 0.4)), ("late", (0.12, 0.2))]:
        for model in ("basic", "team", "full", "factor", "delay", "pick_full"):
            if model == "delay" and name == "trade":
                continue
            prob = p[model][name]
            for cut in cuts:
                k = np.flatnonzero(prob >= cut)
                if not len(k):
                    continue
                q = k[first(u["r"][k], u["clock"][k], prob[k])]
                if len(q) < 10:
                    continue
                truth = y[name][q]
                score = prob[q]
                boot = bootstrap(d, u["r"][q])
                rows.append(
                    dict(
                        test="alert",
                        scope=str(cut),
                        model=model,
                        label=name,
                        n=len(q),
                        a=truth.sum(),
                        b=score.mean(),
                        rate=truth.mean(),
                        lead=np.median(y["wait"][q][truth]) / 64 if truth.any() else np.nan,
                        half=(truth & (y["wait"][q] > 32)).sum(),
                        second=(truth & (y["wait"][q] > 64)).sum(),
                        silent=(truth & u["quiet"][q] & (y["fire"][q] > 32)).sum(),
                        win=y["won"][q].mean(),
                        **boot(truth - score),
                    )
                )


def diagnostic(d, t, u, y, p, a, rows):
    # Observer-only retrospective evidence. Check whether the opponent
    # actually responsible could have been seen or in hearing range.
    z = read()
    ev, _, killer, _ = events(d, z)
    src = killer[t["r"], t["j"]]
    b = np.arange(len(src))
    with np.load(OUT / "cedarview-view-local.npz") as f:
        vis = f["vis"]
    seen = vis[a, 2, u["i"], src[a]]
    reported = vis[b, 3, t["j"], src][a]
    # Align the latest reported gunshot by that killer before the kill.
    m = (ev[:, 5] == 2) & (ev[:, 4] == 1) & (ev[:, 2] >= 0)
    shots = ev[m]
    left, right = np.searchsorted(shots[:, 0], [t["r"], t["r"] + 1])
    lag = np.full(len(src), 999)
    for k, (start, end) in enumerate(zip(left, right, strict=True)):
        which = shots[start:end]
        dt = t["death"][k] - which[:, 1]
        lag[k] = dt[(dt >= 0) & (which[:, 2] == src[k])].min(initial=999)
    use = lag[a] < 16
    # Estimate distance at the emission, interpolating only to cutoff.
    q = np.flatnonzero(use)
    at = t["death"][a[q]] - lag[a[q]] - t["tick"][a[q]]
    hi = z["off"].searchsorted(at)
    lo = hi - 1
    f = (at - z["off"][lo]) / (z["off"][hi] - z["off"][lo])

    def position(h):
        loc = z["x"][u["e"][q], hi, h, :3]
        former = z["x"][u["e"][q], lo, h, :3]
        return loc * f[:, None] + former * (1 - f[:, None])

    distance = np.full(len(a), np.inf)
    distance[q] = np.linalg.norm(position(src[a[q]]) - position(u["i"][q]), axis=1)
    audible = distance <= 2000
    watcher = {
        "killer_seen": seen,
        "shot_500": distance <= 500,
        "shot_1000": distance <= 1000,
        "j_saw": reported,
        "shot_near": audible,
        "near_without_sight": audible & ~seen,
        "near_unmasked": audible & u["loud"],
        "none": ~seen & ~audible,
        "any_seen": u["seen"],
        "loud": u["loud"],
        "step": u["steps"],
        "quiet": u["quiet"],
    }
    for scope, k in {
        "all": np.arange(len(a)),
        "trade": np.flatnonzero(y["trade"]),
        "late": np.flatnonzero(y["late"]),
        "other": np.flatnonzero(y["other"]),
    }.items():
        boot = bootstrap(d, u["r"][k])
        for key, v in watcher.items():
            rows.append(
                dict(
                    test="audit",
                    scope=scope,
                    label=key,
                    n=len(k),
                    a=v[k].sum(),
                    rate=v[k].mean(),
                    **boot(v[k].astype(float)),
                )
            )
    # Earliest per round, plus a split on whether an intervening repeat
    # kill by the opposing shooter occurred, using outcomes only.
    win0 = y["won"][np.searchsorted(a, b)]
    estimated = p["factor"]["win"][np.searchsorted(a, b)]
    trade = grouped(a, y["trade"]) > 0
    killed = grouped(a, y["other"]) > 0
    for key, k in [
        ("first", first(t["r"], t["clock"], estimated)),
        ("repeat", np.flatnonzero(killed)),
        ("no_repeat", np.flatnonzero(~killed)),
    ]:
        est = contrast(d, t["r"][k], trade[k])
        for name, v in [("win", win0), ("residual", win0 - estimated)]:
            rows.append(dict(test="context", scope=key, label=name, **est(v[k])))
    # Compare actual and expected team wins within the same clocks.
    for name in ("trade", "late", "early", "other"):
        yes = grouped(a, y[name]) > 0
        obs = y["won"][np.searchsorted(a, b)]
        prob = p["factor"]["win"][np.searchsorted(a, b)]
        est = contrast(d, t["r"], yes)
        for label, v in [("win", obs), ("residual", obs - prob)]:
            rows.append(dict(test="outcome", scope=name, label=label, **est(v)))


def next_clock(d, t, u, y, a, mat, forms, wait, rows):
    z = read()
    # Strictly after the ally death. Use a 16 tick response window.
    # The +72 pose was never sampled, so exclude age 56 in advance.
    good = u["age"] <= 48
    tick = (u["age"] + 16).clip(max=64)

    def pose(age):
        return z["x"][u["e"], z["off"].searchsorted(age), u["i"]]

    end = pose(tick)
    now = pose(u["age"])
    prev = pose(u["age"] - 16)
    live = (end[:, 5] > 0) & (z["remaining"][u["e"]] > tick)
    anchor = u["aim"]
    reference = anchor - eye(now)
    err = angle(gaze(now), reference)
    turn = err - angle(gaze(end), reference)
    preturn = angle(gaze(prev), reference) - err
    approach = np.linalg.norm(reference, axis=1) - np.linalg.norm(anchor - eye(end), axis=1)
    move = (approach > 20) & live
    follow = (turn >= 10) & live
    back = (turn <= -10) & live
    for scope, flag, select in [
        ("loud", u["loud"], u["quiet"] & ~u["seen"]),
        ("step", u["steps"], u["quiet"] & ~u["seen"]),
        ("near", u["loud"], u["quiet"] & ~u["seen"] & (u["gap"] < 800)),
        ("revealed", u["seen"], ~u["prev_seen"]),
        ("toward", u["gain"] >= 10, ~u["seen"]),
    ]:
        k = np.flatnonzero(good & select)
        calc = contrast(d, u["r"][k], flag[k])
        for label, v in dict(
            prior=preturn >= 10,
            turn=follow,
            away=back,
            advance=move,
            live=live,
            fire=y["fire"] <= 16,
            trade=y["trade"],
            late=y["late"],
        ).items():
            rows.append(dict(test="reaction", scope=scope, label=label, **calc(v[k])))
    keep = good & live & (wait[a] > 16)
    chosen = np.flatnonzero(keep)
    unique, index = np.unique(a[chosen], return_inverse=True)
    peer = np.where(index == np.roll(index, -1), np.arange(len(index)) + 1, np.searchsorted(index, index))
    a0 = mat[np.ix_(chosen, forms["full"])]
    s = [a0]
    specifications = {"freeze": np.arange(a0.shape[1])}

    def add(label, parent, data):
        left = sum(v.shape[1] for v in s)
        specifications[label] = np.r_[specifications[parent], left : left + data.shape[1]]
        s.append(data)

    dist = np.linalg.norm(anchor - eye(end), axis=1)
    gap = np.linalg.norm(u["marker"] - eye(end), axis=1)
    latest = angle(gaze(end), anchor - eye(end))
    add(
        "current",
        "freeze",
        np.c_[
            end[:, 5:8] / [100, 100, 5000],
            end[:, 8] > 0,
            end[:, 9:12],
            end[:, 14] > 0,
            end[:, 5] < now[:, 5],
            dist / 1500,
            gap / 1000,
        ][chosen],
    )
    add("aim", "current", np.c_[latest / 180, np.exp(-latest / 10), latest < 10, latest < 3, latest < 20][chosen])

    def dynamics(delta, first, last):
        advance = np.linalg.norm(anchor - eye(first), axis=1) - np.linalg.norm(anchor - eye(last), axis=1)
        return np.c_[
            delta / 60,
            delta > 10,
            delta < -10,
            advance / 64,
            advance > 20,
            advance < -20,
            np.linalg.norm(eye(last) - eye(first), axis=1) / 64,
            angle(gaze(first), gaze(last)) / 90,
        ][chosen]

    movement = dynamics(turn, now, end)
    add("motion", "aim", movement)
    add("old", "aim", dynamics(preturn, prev, now))
    add("peer", "aim", movement[peer])
    add("actual", "motion", np.c_[y["fire"] <= 16, y["fire"] <= 8, (y["fire"] <= 16) & (latest < 10)][chosen])
    # At the refresh, label late strictly beyond half a second after
    # the new clock. Original death remains the horizon anchor.
    target = dict(trade=y["trade"][chosen], late=(y["trade"] & (y["wait"] > 48))[chosen])
    prob = fit(d, u["r"][chosen], np.column_stack(s), np.column_stack(list(target.values())), specifications)
    p = {}
    for key, values in prob.items():
        p[key] = {label: v / np.maximum(1, grouped(index, v)[index]) for label, v in zip(target, values.T, strict=True)}
    evaluate(
        d, {k: v[unique] for k, v in t.items()}, {k: v[chosen] for k, v in u.items()}, index, target, p, rows, "update"
    )


def role_contrasts(d, t, u, a, y, p, rows):
    # Within the same casualty, compare helpers with and without an
    # anonymous cue. Equal casualty weights, no survivor requirement.
    quiet = u["quiet"] & ~u["seen"]
    for key, flag, eligible, reference in [
        ("loud", u["loud"], quiet, "forward"),
        ("step", u["steps"], quiet, "forward"),
        ("heading", u["gain"] > 8, quiet, "team"),
        ("line", u["forward"], quiet & ~u["wall"], "move"),
        ("direction", u["forward"], quiet & (u["forward"] != u["mirror"]), "move"),
        ("shared", u["shared"], u["seen"], "marker"),
    ]:
        left = eligible & flag
        right = eligible & ~flag
        count = grouped(a, left)
        other = grouped(a, right)
        q = np.flatnonzero((count > 0) & (other > 0))
        if len(q) < 10:
            continue
        boot = bootstrap(d, t["r"][q])
        for name in ("trade", "late", "other", "hit"):
            for adjusted in (False, True):
                v = y[name].astype(float)
                if adjusted:
                    v -= p[reference][name]
                x0 = grouped(a, v * left)[q] / count[q]
                x1 = grouped(a, v * right)[q] / other[q]
                rows.append(
                    dict(
                        test="within_adjusted" if adjusted else "within",
                        scope=key,
                        label=name,
                        n=len(q),
                        a=x0.mean(),
                        b=x1.mean(),
                        **boot(x0 - x1),
                    )
                )
    # Role accuracy and share of incorrect calls attributable to no trade.
    truth = grouped(a, y["trade"])
    for model in ("full", "pick_full"):
        for cut in (0.2, 0.3, 0.4):
            pred = p[model]["trade"]
            k = np.flatnonzero(pred >= cut)
            q = k[first(u["r"][k], u["clock"][k], pred[k])]
            values = dict(
                wrong_helper=(truth[a[q]] > 0) & ~y["trade"][q],
                absent=truth[a[q]] == 0,
                traded_then_lost=y["trade"][q] & (y["selfdeath"][q] < 999),
                repeat=y["other"][q],
                right=y["trade"][q],
            )
            boot = bootstrap(d, u["r"][q])
            for name, v in values.items():
                rows.append(
                    dict(
                        test="result",
                        scope=str(cut),
                        model=model,
                        label=name,
                        n=len(q),
                        a=v.sum(),
                        rate=v.mean(),
                        **boot(v.astype(float)),
                    )
                )


def line_check(d, u, y, p, a, rows):
    # Fixed endpoint at first cutoff. Verify whether a projected opening
    # to that point occurs at +16; death or round ending is a failure.
    z = read()
    eligible = u["quiet"] & ~u["seen"] & ~u["wall"] & (u["age"] <= 48)
    at = u["age"] + 16
    pos = z["x"][u["e"], z["off"].searchsorted(at), u["i"]]
    live = (pos[:, 5] > 0) & (z["remaining"][u["e"]] > at)
    start = eye(pos)
    earlier = z["x"][u["e"], z["off"].searchsorted(u["age"] - 8), u["i"]]
    old = z["x"][u["e"], z["off"].searchsorted(u["age"] - 16), u["i"]]
    now = z["x"][u["e"], z["off"].searchsorted(u["age"]), u["i"]]
    delta = eye(earlier) - eye(old)
    delta[:, 2] = 0
    loc = eye(now)
    path = OUT / "cedarview-open-local.npz"
    if path.exists():
        with np.load(path) as data:
            np.testing.assert_array_equal(data["aim"], u["aim"])
            check, stale, valid = data["lines"]
    else:
        check = np.zeros(len(a), bool)
        stale = check.copy()
        valid = check.copy()
        idx = np.flatnonzero(eligible)
        shift = 2 * (loc - eye(earlier))
        shift[:, 2] = 0
        for name, index in d.iloc[u["r"][idx]].groupby("map").indices.items():
            tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
            scene = rtcore_scene.EmbreeScene()
            mesh = TriangleMesh(scene, tri)
            k = idx[index]
            use = k[live[k]]
            for key in ("aim", "head"):
                check[use] |= clear(scene, start[use], u[key][use])
                stale[k] |= clear(scene, loc[k] + 2 * delta[k], u[key][k])
            valid[k] = True
            active = k[np.linalg.norm(shift[k], axis=1) > 0.01]
            for depth in (0, 16, 32):
                x = loc[active].copy()
                x[:, 2] -= depth
                valid[active] &= clear(scene, x, x + shift[active])
            del mesh, scene, tri
        np.savez_compressed(path, aim=u["aim"], lines=np.stack([check, stale, valid]))
    for key, keep in [
        ("all", eligible),
        ("known", eligible & u["known"]),
        ("probe", eligible & ~u["known"]),
        ("valid", eligible & valid),
        ("new", eligible & ~stale),
    ]:
        on = keep & u["forward"]
        off = keep & ~u["forward"]
        left = grouped(a, on)
        right = grouped(a, off)
        q = np.flatnonzero((left > 0) & (right > 0))
        if len(q) < 10:
            continue
        boot = bootstrap(d, u["r"][np.searchsorted(a, q)])
        for label, val in dict(
            opened=check,
            alive=live,
            fire=y["fire"] <= 16,
            trade=y["trade"],
            late=y["late"],
            early=y["early"],
            residual=y["trade"] - p["move"]["trade"],
            vs_lag=y["trade"] - p["lag"]["trade"],
            gap=u["gap"],
        ).items():
            v = grouped(a, val * on)[q] / left[q]
            w = grouped(a, val * off)[q] / right[q]
            rows.append(dict(test="opening", scope=key, label=label, n=len(q), a=v.mean(), b=w.mean(), **boot(v - w)))

    # Compare the closest-distance pair of discordant helpers at each
    # death, prefiltered on gap balance, independently of outcomes.
    first = np.flatnonzero(eligible & u["forward"])
    second = np.flatnonzero(eligible & ~u["forward"])
    match = np.searchsorted(a[second], a[first])
    stop = np.searchsorted(a[second], a[first], side="right")
    l = np.repeat(first, stop - match)
    h = second[np.repeat(match - np.cumsum(stop - match) + stop - match, stop - match) + np.arange(len(l))]
    gap = np.abs(u["gap"][l] - u["gap"][h])
    order = np.lexsort((gap, a[l]))
    select = order[np.r_[True, np.diff(a[l][order]) != 0]]
    for cut in (150, 300):
        q = select[gap[select] <= cut]
        left = l[q]
        right = h[q]
        boot = bootstrap(d, u["r"][left])
        for label, val in dict(
            opened=check, trade=y["trade"], late=y["late"], vs_lag=y["trade"] - p["lag"]["trade"], gap=u["gap"]
        ).items():
            v = val[left]
            w = val[right]
            rows.append(
                dict(
                    test="pair",
                    scope=str(cut),
                    label=label,
                    n=len(q),
                    a=v.mean(),
                    b=w.mean(),
                    **boot(v.astype(float) - w),
                )
            )


def main():
    d, t, u, x, forms, a, y, wait = prepare()
    p = forecasts(d, t, u, x, forms, a, y, wait)
    rows = []
    evaluate(d, t, u, a, y, p, rows)
    calls(d, u, y, p, rows)
    diagnostic(d, t, u, y, p, a, rows)
    role_contrasts(d, t, u, a, y, p, rows)
    line_check(d, u, y, p, a, rows)
    next_clock(d, t, u, y, a, x, forms, wait, rows)
    pd.DataFrame(rows).to_csv(OUT / "cedarview.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
