"""Allanite. Does a different enemy intercept a potential handoff?

Development only. Use the intact Piedmontite rapid-burst wound clocks.
At read I has wounded J, both are alive and there is at least one other
living player on each side. Each K is one possible teammate of I.
Forecast from spectator knowledge at this read, allowing the burst
to continue or have just stopped. No restrictions on later activity,
death, round duration or assignment. One weight per read, divided
among K. Repeated reads overlap within a round.

Primary specified before fitting. For each K, over the next 64 ticks,
predict the first opposing firearm damage involving K. Five outcomes
are K hits J, J hits K, K hits a different enemy L, L hits K, none.
Ties among different directed pairs go to none. Compare the summed
five-state Brier of Project vs Present on strict held predictions.
Both include Piedmontite Forward's timing, movement and prospective
lines against J, plus the other opponents' present pose, opportunity
and action against K. Project adds approaching threats and chances
against those other opponents. Hidden positions do not establish
what a player perceived. This tests prediction, not intent or effect.

The previous two shots by I were 4..8 ticks apart at the previous
read. Another was due by this read. Stop means I fired no gun in
the intervening eight ticks. See Zoisite and Piedmontite for the
full risk set. No future contact or survival filter. Episodes can
overlap, including with other injuries. First and One select the
first observed opportunity per round and per injury respectively.

Rays use current walls and estimated smoke ellipsoids. Simultaneous
motion of both ends projects 8 and 24 ticks ahead using their last
8 ticks, capped at 32 units per interval. Reject translation through
walls from current eye or torso. Stance, aim and smoke are frozen.
No collision, navigation, real perception or weapon-switch simulation.
Single is Piedmontite Forward focused on J. Pose adds the remaining
opponents' K-directed and K-facing alignment, distance, readiness,
static exposure and recent movement. Present adds prior damage,
discharges and projected firing beat. Stale shifts these extra
gun reports back eight ticks and damage history back sixteen.
Wrong_cue rotates L's history among living alternatives. Project
adds projected access and alignment to them. Reverse negates
displacement. Fixed keeps the present K-L rays. Kinetic ignores
occlusion on projected K-L geometry. Wrong rotates added predictors
among the eligible teammates on that read.

Projected threat is a clear line times exp(-aim error / 12 degrees),
discounted to one fifth for empty ammo, reload or recorded flash.
Hidden requires every current K-L ray blocked in both directions.
New_line adds a projected line from any L at +24. Contested uses
a projected threat to K of at least .20. Same requires K's current
or projected ray to J. Overlap requires both. Pool adds maximum
support for K from a living teammate M including I, and reciprocal
exposures at this read and +24. Shared binds those terms to the
same L. Unlinked rotates which L they address.

Wait is the same five classes with first damage earlier than 16
ticks scored as none. Land, Hit, Switch, Intercept are the four
directions in order. Side combines the last two. Early_side requires
Side and at least 16 ticks before damage and either participant's
next gunfire. Early_shift imposes that on Switch. Long32 and Long64
use 32 or 64 ticks of such lead including hits through +128.
Help forecasts some M landing gun damage on the selected threatening
L within +64 before L damages K. Beaten is the reverse race. Select
L ex ante by greatest +24 projected threat with a .05 weight on
current alignment to break near ties. Safe adds K survival to Help.
Lost, Double and Win score K's death, K and I deaths, and I's side
winning. Survival always through +128 or earlier round end. Clean
adds survival to Land. Side_finish adds survival to Switch.
Side_dead adds death to Intercept. Next, Take and Trade follow
Piedmontite, with Retire requiring I and K both survive Take.

Weighted ridge, penalty 36 with unpenalized intercept, clip and
normalize five-class blocks. Binary heads fit separately. Strict
excludes teams, event and map. Teams excludes teams and event.
Maps excludes the map. Overlapping panels, no reserved data.
Gains reduce Brier. Read-weighted rates, raw candidate event counts.
Aggregate observed and matched rows count candidate opportunities
directly. Match hidden cases by angular error both ways, K movement
and recent firing, stop and main target access. Compare +24 opening
to remaining blocked, weighted by overlap in exact strata. Repeat
with reversed velocities. Gain is observed rate minus comparison
rate (Expected). Resample entire series at fixed held predictions,
without multiple testing adjustment. Secondary results exploratory.

Alerts select earliest threshold crossing per round with highest
score among ties. Gains are observed minus expected. Naming chooses
L using projected threat or opportunity according to predicted
direction, with current scores in Present. Named also gets L right,
Directed also gets direction right. Correct16 requires Directed
plus 16 ticks before damage and either participant's next shot.
Hits32 requires only a correct event with that 32 tick lead.
Median lead is seconds to damage among event hits. Example delays
are ticks at 64 Hz, 999 absent through the observed horizon, and
positions are one-based team slots. Long alerts select only K,
then guess L from stronger projected threat or opportunity.
Long comparisons use Present as a baseline on those same reads.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from epidotecue16 import norm
from garnetcue16 import stats
from history16 import OUT
from onyxcue16 import alerts
from peonycue16 import slot
from piedmontitecue16 import body, cohort, features, labels
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from varisciteview16 import ridge


def outcomes(t, base):
    # Keep timing of both directions for each pair. Include the full
    # clock even when damage starts before a minimum-lead condition.
    raw = np.load(OUT / "popfire-local.npz")["events"]
    r, _, a, b, gun, kind, hp = raw.T
    keep = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (gun == 1) & (kind == 0) & (hp > 0)
    raw = raw[keep]
    q = t["q"]
    lo, hi = np.searchsorted(raw[:, 0], [t["r"], t["r"] + 1])
    count = hi - lo
    g = np.repeat(q, count)
    idx = np.arange(len(g)) + (lo - count.cumsum() + count)[g]
    a, b = raw[idx, 2:4].T
    dt = raw[idx, 1] - t["tick"][g]
    mask = (dt >= 1) & (dt <= 128)
    shape = (len(q), 10, 10)
    when = np.full(shape, 999, np.int16)
    np.minimum.at(when, (g[mask], a[mask], b[mask]), dt[mask])
    extended = when.copy()
    when[when > 64] = 999
    mask = (dt <= 0) & (dt >= -31)
    seen = np.full(shape, -999, np.int16)
    np.maximum.at(seen, (g[mask], a[mask], b[mask]), dt[mask])
    older = np.full_like(seen, -999)
    stale = (dt >= -31) & (dt <= -16)
    np.maximum.at(older, (g[stale], a[stale], b[stale]), dt[stale])
    t.update(seen=seen, stale=older, when=when)
    rows, k = np.where(t["ally"])
    t.update(rows=rows, k=k)
    h = np.arange(len(rows))
    j = t["j"][rows]
    future = np.c_[when[rows, k, :], when[rows, :, k]]
    first = future.argmin(1)
    lag = future[h, first]
    rival = first % 10
    directed = first >= 10
    other = rival != j
    unique = (future == lag[:, None]).sum(1) == 1
    role = np.where(unique, 2 * other + directed, 4)
    t.update(lag=lag, opponent=np.where(unique, rival, -1), role=role)
    assert (t["live"][rows[unique], rival[unique]]).all()
    assert np.all((~unique) | (k // 5 != rival // 5))
    died = t["dead"][rows, k] <= 128
    dead_i = t["dead"][rows, t["i"][rows]] <= 128
    switched = base["take"][rows, k % 5]
    shot = t["fired"][rows, k]
    quiet = (shot >= 16) & (t["fired"][rows, rival] >= 16)
    extra = dict(
        land=role == 0,
        hit=role == 1,
        switch=role == 2,
        intercept=role == 3,
        later=(role == 3) & (lag >= 16),
        clean=(role == 0) & ~died,
        any_target=when[rows, k, j] <= 64,
        take=switched,
        next=base["next"][rows, k % 5],
        trade=base["trade"][rows, k % 5],
        lost=died,
        double=died & dead_i,
        retire=switched & ~dead_i & ~died,
        win=t["win"][rows],
        side=(role == 2) | (role == 3),
        fire=shot <= 64,
        early_side=(role >= 2) & (role < 4) & quiet & (lag >= 16),
        side_dead=(role == 3) & died,
        side_finish=(role == 2) & ~died,
        early_shift=(role == 2) & quiet & (lag >= 16),
    )
    delayed = np.where(lag >= 16, role, 4)
    longer = np.c_[extended[rows, k, :], extended[rows, :, k]]
    order = longer.argmin(1)
    next_tick = longer[h, order]
    other_person = order % 10
    unambiguous = (longer == next_tick[:, None]).sum(1) == 1
    lead = np.minimum.reduce([next_tick, shot, t["fired"][rows, other_person]])
    t.update(long_lag=next_tick, long_other=other_person)
    for ticks in [32, 64]:
        extra["long" + str(ticks)] = unambiguous & (other_person != j) & (lead >= ticks)
    names = list(extra)
    y = np.c_[np.eye(5)[role], np.eye(5)[delayed], *list(extra.values())].astype(float)
    return y, names


def traces(t):
    # Same static field as Piedmontite. Compute all ordered opponent
    # rays, once per map. Reject translated poses through a static wall.
    x, past = t["cur"], t["last_pose"]
    eye = body(x, 64, 18)
    chest = body(x, 45, 14)
    before_eye = body(past, 64, 18)
    before_chest = body(past, 45, 14)
    delta = x[..., :3] - past[..., :3]
    delta *= 32 / norm(delta).clip(min=32)[..., None]
    group = t["frame"]
    params = pd.concat([group.assign(seconds=t["clock"] - lag) for lag in [0, 0.125]], ignore_index=True)
    smoke = clouds(params)
    sides = np.arange(10) // 5
    live = t["live"]
    ok = live[:, :, None] & live[:, None, :] & (sides[None, :] != sides[:, None])
    keys = {"view": 0, "old": 0, "ahead": 1, "later": 3, "back": -1, "back_far": -3}
    trace = {key: np.zeros_like(ok) for key in keys}
    pos = {}
    for key in keys:
        pos[key] = (past if key == "old" else x).copy()
    for name, idx in group.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        local, k, l = np.where(ok[idx])
        r = idx[local]
        local_i, w = np.where(live[idx])
        g = idx[local_i]
        for key, h in keys.items():
            if h:
                move = h * delta[g, w]
                free = clear(scene, eye[g, w], eye[g, w] + move) & clear(scene, chest[g, w], chest[g, w] + move)
                pos[key][g, w, :3] += move * free[:, None]
            if key == "old":
                a = before_eye[r, k]
                b = before_chest[r, l]
                c = before_eye[r, l]
                row = r + len(group)
            else:
                a = body(pos[key][r, k], 64, 18)
                b = body(pos[key][r, l], 45, 14)
                c = body(pos[key][r, l], 64, 18)
                row = r
            view = clear(scene, a, b) | clear(scene, a, c)
            trace[key][r, k, l] = view & ~obscured(smoke, row, a, b)
        del mesh, scene, tri
    # Only Forward and its nested controls enter the fits below.
    target = {key: v[t["q"], :, t["j"]] for key, v in trace.items()}
    for key in ["solo", "only_j"]:
        target[key] = target["view"]
    r, k, forms = features(t, target)
    np.testing.assert_array_equal(r, t["rows"])
    np.testing.assert_array_equal(k, t["k"])
    return trace, pos, forms["forward"]


def context(t, trace, pos, single):
    # K cases index adjacent rows within a clock. L candidates are
    # opponents other than J. Never take the eventual opponent as input.
    rows, k = t["rows"], t["k"]
    h = np.arange(len(rows))
    i = t["i"][rows]
    j = t["j"][rows]
    other = t["helper"][rows]
    assert other.any(1).all()
    x = pos["view"]
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] == 0)
    current = t["shots"] >= -7
    fast = t["shots"] >= -3
    # Approximate another shooter's next available beat from two
    # previous weapon emissions. None of these use damage after read.
    dt = np.where(t["recent"], np.arange(-15, 1)[None, :, None], -100)
    cadence = np.sort(dt, axis=1)
    prev, last = cadence[:, -2], cadence[:, -1]
    gap = last - prev
    rapid = (gap >= 4) & (gap <= 8) & (prev > -100)
    near = rapid & (last + gap <= 3) & (last + gap >= 0)
    level = 0.2 + 0.8 * ready
    risk = t["seen"] >= -15

    def peak(table):
        return np.where(other, table, 0).max(1)

    def pick(table):
        return np.where(other, table, -1).argmax(1)

    def opponent(deg):
        return deg[rows, :, k], deg[rows, k, :]

    angular = degrees(x)
    here, away = opponent(angular)
    sight, access = opponent(trace["view"])
    threat = np.exp(-here / 12)
    attack = np.exp(-away / 12)
    distance = norm(x[rows, :, :3] - x[rows, k, None, :3])
    close = np.exp(-distance / 700)
    align = threat * sight
    align_out = attack * access
    aligned = align * level[rows]
    exposed = align_out * level[rows, k, None]
    current_aim = np.exp(-angular[rows, k, j] / 12)
    target = current_aim * trace["view"][rows, k, j]
    last_angle = degrees(pos["old"])
    prior_in, prior_out = opponent(last_angle)
    wall0, wall1 = opponent(trace["old"])
    event_in, event_out = opponent(risk)
    dx = norm(x[:, :, :3] - pos["old"][:, :, :3]).clip(max=32) / 32
    loc = level[rows]
    core = np.c_[
        peak(threat),
        peak(attack),
        peak(close),
        peak(threat * close),
        peak(attack * close),
        peak(sight),
        peak(access),
        peak(align),
        peak(align_out),
        peak(align * align_out),
        peak(align * close),
        peak(align_out * close),
        peak(sight * close),
        peak(aligned),
        peak(exposed),
        peak(align**3),
        peak(align_out**3),
        peak(exposed * aligned),
        peak(loc * close),
        peak(wall0),
        peak(wall1),
        peak(np.exp(-prior_in / 12) * wall0),
        peak(np.exp(-prior_out / 12) * wall1),
        peak((~wall0) * aligned),
        peak((~wall1) * exposed),
        peak(dx[rows] * align),
        peak(dx[rows] * close),
        peak(aligned) * dx[rows, k],
        peak(align * x[rows, :, 5] / 100),
        peak(align * x[rows, :, 7] / 4000),
        peak(aligned) * target,
        peak(exposed) * target,
        np.sum(other & ((here < 20) & sight), 1),
        np.sum(other & ((away < 20) & access), 1),
    ]

    def timing(shift=0, unlinked=False):
        in_signal, ou_signal = (event_in, event_out) if not shift else opponent(t["stale"] >= -31)
        hot = t["recent"][:, 8 - shift : 16 - shift].any(1)
        burst = t["recent"][:, 8 - shift : 16 - shift].sum(1)
        latest = t["recent"][:, 12 - shift : 16 - shift].any(1)
        if shift:
            past = np.concatenate([t["old"], t["recent"][:, :8]], axis=1)
            tempo = np.sort(np.where(past, np.arange(-23, -7)[None, :, None], -100), axis=1)
            space = tempo[:, -1] - tempo[:, -2]
            dense = (space >= 4) & (space <= 8) & (tempo[:, -2] > -100)
            ready_again = dense & (tempo[:, -1] + space + 8 <= 3) & (tempo[:, -1] + space + 8 >= 0)
        else:
            dense = rapid
            ready_again = near

        def align_events(v):
            return v[h[:, None], rot] if unlinked else v

        fresh, volume, soon, chain, rhythm = [align_events(v[rows]) for v in [hot, burst, latest, dense, ready_again]]
        received = align_events(in_signal)
        dealt = align_events(ou_signal)
        return np.c_[
            peak(received),
            peak(dealt),
            peak(received * align),
            peak(dealt * align_out),
            peak(fresh * threat),
            peak(fresh * attack),
            peak(fresh * align),
            peak(fresh * align_out),
            peak(volume * align),
            peak(volume * threat),
            peak(soon * align),
            peak(soon * align_out),
            peak(chain * align),
            peak(rhythm * align),
            peak(chain),
            peak(fresh * close),
            peak(chain * close),
            peak(align * fresh * align_out),
            peak(fresh * align) * target,
            peak(align_out * hot[rows, k, None]),
        ]

    # Rotate available L signals within row, and K opportunity blocks
    # among available allies on the same read, preserving team counts.
    slot_ids = np.arange(10)

    def rotate(mask):
        return np.where(mask[:, None, :], (slot_ids[None, None, :] - slot_ids[None, :, None] - 1) % 10, 99).argmin(2)

    rot = rotate(t["helper"])[rows]
    peer = rotate(t["ally"])[rows, k]
    inv = np.full(t["live"].shape, -1)
    inv[rows, k] = h
    shuffle = inv[rows, peer]
    np.testing.assert_array_equal(np.sort(shuffle), h)
    cues = timing()
    current_other = np.c_[single, core]
    present = np.c_[current_other, cues]
    t.update(
        min_in=np.where(other, here, 190).min(1),
        min_out=np.where(other, away, 190).min(1),
        speed=dx[rows, k],
        open_other=peak(sight).astype(bool),
        open_k=peak(access).astype(bool),
        open_target=trace["view"][rows, k, j],
        open_original=trace["view"][rows, i, j],
        pressure=peak(aligned),
        opposing=peak(exposed),
        aim_target=current_aim,
        current_actor=pick(0.95 * aligned + 0.05 * threat),
        toward=pick(0.95 * exposed + 0.05 * attack),
    )

    def encounter(key, frozen=False, blind=False):
        theta = degrees(pos[key])
        inbound, outbound = opponent(theta)
        line = trace["view" if frozen else key]
        inside, outside = opponent(line)
        if blind:
            inside = outside = other
        seen = np.exp(-inbound / 12) * inside
        acted = np.exp(-outbound / 12) * outside
        danger = seen * loc
        chance = acted * level[rows, k, None]
        aim = np.exp(-theta[rows, k, j] / 12) * line[rows, k, j]
        opening = inside & ~sight
        emerging = outside & ~access
        update = np.c_[
            peak(inside),
            peak(outside),
            peak(seen),
            peak(acted),
            peak(seen * acted),
            peak(danger),
            peak(chance),
            peak(seen * current[rows]),
            peak(acted * current[rows, k, None]),
            peak(opening),
            peak(emerging),
            peak(opening * danger),
            peak(emerging * chance),
            peak(inside * threat),
            peak(outside * attack),
            peak(danger) * aim,
            peak(chance) * aim,
            peak(seen * near[rows]),
            peak(acted * fast[rows]),
            peak(danger * close),
        ]
        if key == "later" and not frozen and not blind:
            t.update(
                upcoming=peak(inside).astype(bool),
                projected_target=line[rows, k, j],
                projected_original=line[rows, i, j],
                new_risk=peak(danger),
                new_chance=peak(chance),
                looming=pick(0.95 * danger + 0.05 * threat),
                backing=pick(0.95 * chance + 0.05 * attack),
            )
        return update

    now = np.c_[encounter("ahead"), encounter("later")]
    back = np.c_[encounter("back"), encounter("back_far")]
    frozen = np.c_[encounter("ahead", True), encounter("later", True)]
    t["reversed"] = peak(trace["back_far"][rows, :, k]).astype(bool)
    travel = np.c_[encounter("ahead", blind=True), encounter("later", blind=True)]
    lead = np.c_[present, now]
    # Potential simultaneous support. For L challenging K, does some
    # living M other than K on I's side cover that L at the same time?
    # Pool cannot associate the M lines with the L challenging K.
    allies = t["ally"][rows].copy()
    allies[h, k] = False
    allies[h, i] = True

    def backing(key):
        theta = degrees(pos[key])
        reach = np.exp(-theta / 12) * trace[key] * level[:, :, None]
        broad = reach[rows] * allies[:, :, None]
        friends = broad.max(1)
        free = (reach.transpose(0, 2, 1)[rows] * allies[:, :, None]).max(1)
        target_strength = reach[rows, k, j]
        rival_strength = reach[rows, j, k]
        danger, own = opponent(reach)
        stage = reach[rows, i, j]
        same = reach[rows, i]
        overlap = target_strength * stage
        pool = np.c_[
            peak(friends),
            peak(free),
            peak(same),
            peak(friends * free),
            target_strength,
            rival_strength,
            stage,
            overlap,
            peak(danger) * peak(friends),
            peak(own) * peak(friends),
            overlap * peak(danger),
            overlap * peak(own),
        ]

        def linked(place):
            a = friends[h[:, None], place]
            b = free[h[:, None], place]
            c = same[h[:, None], place]
            return np.c_[
                peak(a * danger),
                peak(a * own),
                peak(c * danger),
                peak(c * own),
                peak(danger * b),
                peak(own * b),
                peak(danger * (1 - a)),
                peak(own * (1 - b)),
                peak(a * danger) * target_strength,
                peak(a * own) * target_strength,
                peak(a * danger * current[rows]),
                peak(a * own) * current[rows, k],
            ]

        if key == "later":
            t["watch"] = friends[h, t["looming"]]
            t["dual"] = overlap
            t["target_strength"] = target_strength
            t["rival_strength"] = rival_strength
            t["original_strength"] = stage
        return pool, linked(slot_ids), linked(rot)

    support = [backing(key) for key in ["view", "later"]]
    summaries, pair, split = [np.column_stack(p) for p in zip(*support, strict=True)]
    team = np.c_[lead, summaries]
    return dict(
        kinetic=np.c_[present, travel],
        shared=np.c_[team, pair],
        pool=team,
        unlinked=np.c_[team, split],
        single=single,
        pose=current_other,
        present=present,
        project=lead,
        reverse=np.c_[present, back],
        wrong=np.c_[present, now[shuffle]],
        fixed=np.c_[present, frozen],
        stale=np.c_[current_other, timing(8)],
        wrong_cue=np.c_[current_other, timing(unlinked=True)],
    )


def protective(t, y, names):
    # Use the prospectively selected L for every method. Before
    # checking outcomes, select M from I's side excluding K only.
    q = t["rows"]
    k = t["k"]
    l = t["looming"]
    assert t["helper"][q, l].all()
    v = t["ally"][q].copy()
    h = np.arange(len(k))
    v[h, k] = False
    v[h, t["i"][q]] = True
    attacks = np.where(v, t["when"][q, :, l], 999)
    lag = attacks.min(1)
    incoming = t["when"][q, l, k]
    first = (lag < incoming) & (lag <= 64)
    hurt = (incoming < lag) & (incoming <= 64)
    t.update(help=first, help_lag=lag, help_actor=attacks.argmin(1), beaten=hurt)
    direct = first & (t["dead"][q, k] > 128)
    return np.c_[y, first, hurt, direct], names + ["help", "beaten", "safe"]


def fit(t, y, forms):
    rows = t["rows"]
    keep = np.ones(len(rows), bool)
    result = {panel: {} for panel in t["folds"]}
    weights = 1 / t["legal"].sum(1)[rows]
    # Equal weight per clock in fitting and scoring. Scale to mean
    # candidate weight one so regularization stays fixed.
    w = np.sqrt(weights / weights.mean())[:, None]
    for name, x in forms.items():
        assert np.isfinite(x).all()
        pred = ridge(x * w, y * w, keep, t["group"][rows], t["folds"], 36, True)
        for panel, raw in pred.items():
            p = (raw / w).clip(0.00001, 0.99999)
            for start in [0, 5]:
                a = p[:, start : start + 5]
                a /= a.sum(1, keepdims=True)
            result[panel][name] = p
    return result


def masks(t):
    q = t["q"]
    r = t["rows"]
    once = np.zeros(len(q), bool)
    once[np.unique(t["u"], return_index=True)[1]] = True
    first = np.zeros(len(q), bool)
    first[alerts(t, 0, q >= 0, -t["age"])] = True
    off = ~t["open_other"] & ~t["open_k"]
    route = off & t["upcoming"]
    threat = t["new_risk"] >= 0.20
    near = t["projected_target"] | t["open_target"]
    quiet = (t["shots"][r, t["k"]] < -15) & (t["shots"][r, t["looming"]] < -15)
    return dict(
        all=r >= 0,
        first=first[r],
        one=once[r],
        stopped=t["stop"][r],
        multiple=t["legal"][r].sum(1) > 1,
        hidden=off,
        new_line=route,
        quiet=quiet,
        contested=threat,
        same=near,
        overlap=near & threat,
    )


def summarize(t, m):
    r = t["rows"][m]
    n = np.bincount(r, minlength=len(t["q"]))
    which = n > 0

    def avg(x):
        return np.bincount(r, weights=x[m], minlength=len(n))[which] / n[which]

    return t["frame"][which], avg


def evaluate(t, y, names, bank):
    subs = masks(t)
    summary = {k: summarize(t, m) for k, m in subs.items()}
    tasks = dict(fight=slice(5), wait=slice(5, 10))
    tasks.update({k: slice(j + 10, j + 11) for j, k in enumerate(names)})
    pairs = [
        ("pose", "single"),
        ("present", "pose"),
        ("present", "stale"),
        ("present", "wrong_cue"),
        ("project", "present"),
        ("project", "single"),
        ("project", "kinetic"),
        ("project", "fixed"),
        ("project", "reverse"),
        ("project", "wrong"),
        ("shared", "project"),
        ("shared", "pool"),
        ("shared", "unlinked"),
    ]
    rows = []
    for split, models in bank.items():
        for a, b in pairs:
            for key, sl in tasks.items():
                if split != "strict" and key not in [
                    "fight",
                    "wait",
                    "lost",
                    "win",
                    "safe",
                    "help",
                    "early_side",
                    "long32",
                    "long64",
                ]:
                    continue
                if b in ["wrong", "reverse", "fixed", "kinetic", "stale", "wrong_cue"] and key not in [
                    "fight",
                    "wait",
                    "early_side",
                    "intercept",
                    "lost",
                    "win",
                    "long32",
                    "long64",
                ]:
                    continue
                if a != "shared" and key in ["safe", "help", "beaten"]:
                    continue
                if (
                    a == "shared"
                    and b != "project"
                    and key not in ["fight", "wait", "safe", "help", "beaten", "next", "take", "win", "lost", "trade"]
                ):
                    continue
                if a == "present" and key not in ["fight", "wait", "intercept", "lost", "win", "early_side"]:
                    continue
                aa = models[a][:, sl]
                bb = models[b][:, sl]
                truth = y[:, sl]
                error = ((aa - truth) ** 2).sum(1)
                old = ((bb - truth) ** 2).sum(1)
                if truth.shape[1] > 1:
                    hits = 1 - truth[:, -1]
                    p = 1 - aa[:, -1]
                else:
                    hits = truth.ravel()
                    p = aa.ravel()
                for sub, m in subs.items():
                    if sub != "all" and (
                        split != "strict"
                        or not (
                            (
                                a == "project"
                                and b == "present"
                                and key in ["fight", "wait", "early_side", "lost", "take", "trade", "win"]
                            )
                            or (a == "shared" and b == "pool" and key in ["help", "safe"])
                        )
                    ):
                        continue
                    sf, avg = summary[sub]
                    gain = avg(old - error)
                    rows.append(
                        dict(
                            split=split,
                            test=key,
                            model=a,
                            ref=b,
                            subset=sub,
                            n=len(sf),
                            cases=m.sum(),
                            events=hits[m].sum(),
                            rate=avg(hits).mean(),
                            expected=avg(p).mean(),
                            err=avg(error).mean(),
                            prev=avg(old).mean(),
                            gain=gain.mean(),
                            **stats(sf, gain),
                        )
                    )
    return pd.DataFrame(rows)


def warnings(t, y, names, bank):
    r, k = t["rows"], t["k"]
    f = t["frame"].iloc[r]
    table = []
    groups = masks(t)
    sub = {name: t[name][r] for name in ["r", "tick"]}
    for model in ["present", "project"]:
        p = bank["strict"][model]
        primary = model == "project"
        left = t["backing" if primary else "toward"]
        right = t["looming" if primary else "current_actor"]
        for label, levels in [
            ("side", [0.25, 0.5, 0.7]),
            ("early_side", [0.15, 0.25, 0.4]),
            ("intercept", [0.15, 0.25]),
        ]:
            col = names.index(label) + 10
            score = p[:, col]
            orientation = (
                (p[:, 2] >= p[:, 3]) if label == "side" else (p[:, names.index("early_shift") + 10] * 2 >= score)
            )
            if label == "intercept":
                orientation = np.zeros(len(score), bool)
            who = np.where(orientation, left, right)
            actual = y[:, col] > 0
            directed = (t["role"] == np.where(orientation, 2, 3)) & (t["opponent"] == who)
            for visible in ["all", "hidden"]:
                for level in levels:
                    a = alerts(sub, 0, groups[visible] & (score >= level), score)
                    if len(a) < 2:
                        continue
                    good = a[actual[a]]
                    wait = np.minimum(t["fired"][r[good], k[good]], t["fired"][r[good], t["opponent"][good]])
                    overlap = np.minimum(wait, t["lag"][good])
                    gap = actual[a] - score[a]
                    table.append(
                        dict(
                            test=label,
                            subset="alert_" + visible,
                            split="strict",
                            model=model,
                            ref="forecast",
                            n=len(a),
                            events=len(good),
                            rate=actual[a].mean(),
                            expected=score[a].mean(),
                            level=level,
                            named=(who[good] == t["opponent"][good]).sum(),
                            directed=directed[good].sum(),
                            correct16=(directed[good] & (overlap >= 16)).sum(),
                            hits32=(overlap >= 32).sum(),
                            median_s=np.median(t["lag"][good]) / 64 if len(good) else np.nan,
                            gain=gap.mean(),
                            **stats(f.iloc[a], gap),
                        )
                    )
                    if primary and visible == "hidden" and label == "early_side" and level == 0.25:
                        gain = score - bank["strict"]["present"][:, col]
                        for hit in [True, False]:
                            keep = (actual & directed) if hit else ~actual
                            eligible = a[keep[a]]
                            for u in eligible[np.argsort(-gain[eligible])[:4]]:
                                row = r[u]
                                meta = f.iloc[u]
                                print(
                                    "example",
                                    hit,
                                    meta["demo"],
                                    meta["round"],
                                    "r,tick",
                                    sub["r"][u],
                                    sub["tick"][u],
                                    "wound",
                                    t["wound"][row],
                                    "I/J/K/L",
                                    *[slot(value) for value in (t["i"][row], t["j"][row], k[u], who[u])],
                                    "K_out",
                                    int(orientation[u]),
                                    "old/project",
                                    round(score[u] - gain[u], 3),
                                    round(score[u], 3),
                                    "role",
                                    t["role"][u],
                                    "actual",
                                    slot(t["opponent"][u]),
                                    t["lag"][u],
                                    "shots",
                                    *t["fired"][row, [k[u], who[u]]],
                                    "dead",
                                    *t["dead"][row, [k[u], who[u]]],
                                    "win",
                                    t["win"][row],
                                    "pause",
                                    t["stop"][row],
                                )
    # Longer horizons use the full two-second outcome record.
    for model in ["present", "project"]:
        p = bank["strict"][model]
        if model == "project":
            who = np.where(t["new_chance"] >= t["new_risk"], t["backing"], t["looming"])
        else:
            who = np.where(t["opposing"] >= t["pressure"], t["toward"], t["current_actor"])
        for name in ["long32", "long64"]:
            h = 10 + names.index(name)
            score = p[:, h]
            for level in [0.10, 0.15, 0.20, 0.25]:
                a = alerts(sub, 0, score >= level, score)
                if len(a) < 2:
                    continue
                good = a[y[a, h] > 0]
                gap = y[a, h] - score[a]
                table.append(
                    dict(
                        test=name,
                        subset="alert_all",
                        split="strict",
                        model=model,
                        ref="forecast",
                        level=level,
                        n=len(a),
                        events=len(good),
                        rate=len(good) / len(a),
                        expected=score[a].mean(),
                        gain=gap.mean(),
                        named=(t["long_other"][good] == who[good]).sum(),
                        median_s=np.median(t["long_lag"][good]) / 64 if len(good) else np.nan,
                        **stats(f.iloc[a], gap),
                    )
                )
    return pd.DataFrame(table)


def situations(t, y, names):
    # Distinguish I and K sharing J from a second duel. These cells
    # have overlapping clocks. Their rates alone are descriptive.
    r = t["rows"]
    groups = masks(t)
    shared = t["dual"] > 0.04
    exposed = t["new_risk"] > 0.20
    j = t["target_strength"] > 0.1
    rival = exposed | (t["new_chance"] > 0.20)
    blocked = groups["hidden"]
    upcoming = t["upcoming"]
    rows = []
    tasks = {
        name: y[:, 10 + names.index(name)]
        for name in ["side", "early_side", "next", "take", "trade", "lost", "double", "win", "help", "safe"]
    }
    for title, idx in [
        ("shared", shared),
        ("separate", rival & ~j),
        ("both", rival & j),
        ("target", ~rival & j),
        ("closed", blocked & ~upcoming),
        ("opens", blocked & upcoming),
        ("back", blocked & t["reversed"]),
        ("support", exposed & (t["watch"] > 0.20)),
        ("alone", exposed & (t["watch"] <= 0.20)),
    ]:
        if not idx.any():
            continue
        for task, value in tasks.items():
            rows.append(
                dict(
                    test=task,
                    subset=title,
                    split="descriptive",
                    model="observed",
                    n=len(np.unique(r[idx])),
                    cases=idx.sum(),
                    events=value[idx].sum(),
                    rate=value[idx].mean(),
                )
            )
    # Contrast forward openings with still blocked within cells of
    # similar K and L aim, recent K fire, movement and access to J.
    # Repeat for a reversed path with the same strata, same sample.
    idx = blocked
    series = pd.factorize(t["frame"].series.to_numpy()[r[idx]])[0]
    cells = np.c_[
        t["speed"] > 0.5,
        t["shots"][r, t["k"]] >= -15,
        groups["same"],
        np.digitize(t["min_in"], [12, 35]),
        np.digitize(t["min_out"], [12, 35]),
        t["stop"][r],
    ][idx]
    code = pd.factorize(pd.MultiIndex.from_arrays(cells.T))[0]
    n = series.max() + 1
    buckets = code.max() + 1
    rng = np.random.default_rng(916)
    w = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, 2000)])

    def mass(val):
        state = np.zeros((n, buckets))
        np.add.at(state, (series, code), val)
        return w @ state

    for title, pa in [("forward", upcoming), ("reverse", t["reversed"])]:
        a = pa[idx]
        u, v = mass(a), mass(~a)
        total = (u + v).clip(min=1)
        overlap = (u * v / total).sum(1)
        keep = (u[0] * v[0] > 0)[code]
        for key, outcome in tasks.items():
            yes = (mass(a * outcome[idx]) * v / total).sum(1) / overlap
            no = (mass(~a * outcome[idx]) * u / total).sum(1) / overlap
            low, high = np.quantile(yes - no, [0.025, 0.975])
            rows.append(
                dict(
                    test=key,
                    subset="matched",
                    model=title,
                    ref="blocked",
                    split="descriptive",
                    n=len(np.unique(r[idx][keep])),
                    cases=keep.sum(),
                    opened=(a & keep).sum(),
                    rate=yes[0],
                    expected=no[0],
                    gain=yes[0] - no[0],
                    series_low=low,
                    series_high=high,
                )
            )
    return pd.DataFrame(rows)


def main():
    t = cohort()
    y, names = outcomes(t, labels(t))
    trace, poses, base = traces(t)
    forms = context(t, trace, poses, base)
    y, names = protective(t, y, names)
    bank = fit(t, y, forms)
    table = pd.concat(
        [evaluate(t, y, names, bank), warnings(t, y, names, bank), situations(t, y, names)], ignore_index=True
    )
    table.to_csv(OUT / "allanitecue.csv", index=False, float_format="%.9f")
    cols = ["test", "n", "cases", "events", "err", "prev", "gain", "series_low", "series_high"]
    show = (table.model == "project") & (table.ref == "present") & (table.split == "strict") & (table.subset == "all")
    print(table.loc[show, cols].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
