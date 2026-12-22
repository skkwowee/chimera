"""Piedmontite. Who picks up the interrupted burst on the SAME target?

Development spectator analysis, using Zoisite rapid-burst decisions.
Retain intact shooter I and victim J with at least one living teammate
of I at the read. Other living opponents must still be present as in
Zoisite. No screen for future activity or survival. An interruption
means I missed an expected shot in the last eight ticks, observed now.
Keep ongoing bursts as controls, one vote per qualifying read.

Primary set before fitting. Forecast which teammate K next deals
positive opposing firearm damage to J in +1..64 ticks, strictly before
I fires again. Same-tick collisions between teammates go to None.
Include other fights, deaths, no event and short rounds as negatives.
Strict summed Brier includes the None class. Compare the fresh movement
and aim update with a static view and discharge histories at this
same tick. Forecast inputs are spectator data. The first observed
damage identifies a target but a gun discharge alone does not.
The result cannot establish planned coordination or causal protection.

Take is the primary. Swing vs Clock. Next drops the condition on I's
next shot. Cover and Later require Next with at least 16 and 32 ticks
respectively before K's first new shot, which must occur by the hit.
Wait is Take with that 16 tick requirement. Fresh adds 16 ticks of
K's prior personal silence to Take. Alive and Both_live respectively
require K, or I and K, surviving Take through +128. Conversion requires
Take and K killing J with a gun by +128 and surviving. Shot asks which
teammate K uniquely fires first among their team by +64, regardless of
target. Trade requires J to kill I by gun and K to gun down J strictly
later and survive through +128. All earlier endings stay in, survival
ends at round end. Repeated clocks overlap, even across wounds. One
means first qualifying clock per wound and First means per round.

Observations end at the decision tick. Gear contains team aggregates
including shot volume, player resources, clock and spacing between
I and K. Facing adds current angular alignment and target distances.
Static adds direct geometric sight lines. Pause adds the interrupted
burst flag and alignment interactions. Clock adds observed firing
history and timing including I's approximate next beat. Helper uses
a subset focused on K. Swing adds changes in movement, bearing and
line over the last eight ticks. Forward adds head or torso access
after 8 and 24 more ticks extrapolating both ends from those same
last eight ticks. Freeze stance, smoke and gaze. Reject translation
with blocked eye or chest path. This ignores gravity and momentum,
player collisions, changes of weapon or direction, and smoke effects
outside a simple ellipsoid. Backward flips motion, Solo or Target
projects only the firing side or J at +24. Wrong and Swap rotate
the extra Swing or Forward predictors among K candidates. The same
assignment is unavoidable when only one teammate lives.

Fit player ridge rates, penalty 24, unpenalized intercept, clip and
shrink sums above 1. The omitted probability goes to None. Single
outcomes average candidate estimates at the read, e.g. I's win,
I or J death by +128 and J gun damage on I in the next 64 ticks.
Stage multiplies predicted Next by the conditional event estimate
fit on training Next events only. Race instead uses K's discharge
or damage to J strictly before I fires, by +64, as an intermediate.
Conditional fits use penalty 40. Strict excludes teams, tournament
and map. Teams excludes teams and tournament. Maps excludes map.
These refits overlap. Gains are Brier reductions. Positive named
counts are correct top player picks on actual events. Rates in
alert rows use the first qualifying call per round, with interrupted
calls screened separately. Ties use higher score, then row order.
Lead is median seconds from read to hit. Before16 and Before32
also require that much time to the actor's own shot. No minimum
lead for the main label. Slots in examples start at 1, delays in
ticks at 64 Hz and 999 means absent through +128.

Exploratory matched contrasts weight cells by product of group sizes
over total size. Compare forward or reversed +24 access in cases
with every K line blocked, or interruptions vs continued fire on
all reads. Gain is rate minus comparison rate (Expected). Opened is
size of the first group in overlapping strata. Any_hit, Any_fire,
Refire concern K damage to J regardless of order, a K shot anywhere,
or another I shot respectively by +64. Actor compares the best
aligned K among projected lines against the best aligned K overall
at those same clocks. Alerts use actual minus expected. Resample
whole series with predictions held fixed. Secondary analyses were
explored on these development panels with no multiplicity correction.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from epidotecue16 import norm
from garnetcue16 import stats
from history16 import OUT
from labradoritecue16 import wrap
from onyxcue16 import alerts
from peonycue16 import slot
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from varisciteview16 import ridge
from zoisitecue16 import assemble


def cohort():
    raw, _ = assemble()
    i = raw["i"]
    sides = i[:, None] // 5 * 5 + np.arange(5)
    candidates = raw["live"][raw["q"][:, None], sides] & (sides != i[:, None])
    mask = candidates.any(1) & raw["live"][raw["q"], raw["j"]]
    t = {k: v[mask] for k, v in raw.items() if isinstance(v, np.ndarray) and len(v) == len(mask)}
    t.update(
        frame=raw["frame"][mask].reset_index(drop=True),
        folds=raw["folds"],
        q=np.arange(mask.sum()),
        s=sides[mask],
        legal=candidates[mask],
    )
    t["ally"] = t["live"] & (np.arange(10) // 5 == t["i"][:, None] // 5)
    t["ally"][t["q"], t["i"]] = False
    assert t["group"].max() + 1 == len(t["folds"]["strict"][0][0])
    assert (t["cur"][t["q"], t["i"], 5] > 0).all()
    return t


def labels(t):
    # Read combat records inside each round, never after its end.
    raw = np.load(OUT / "popfire-local.npz")["events"]
    raw = raw[raw[:, 5] <= 2]
    q, i, j, s = t["q"], t["i"], t["j"], t["s"]
    lo, hi = np.searchsorted(raw[:, 0], [t["r"], t["r"] + 1])
    num = hi - lo
    g = np.repeat(q, num)
    rows = raw[np.arange(len(g)) + (lo - num.cumsum() + num)[g]]
    delta = rows[:, 1] - t["tick"][g]
    m = (delta >= -31) & (delta <= 128)
    g, delta = g[m], delta[m]
    a, b, gun, kind, hp = rows[m, 2:].T
    opp = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (gun == 1)
    shot = (a >= 0) & (gun == 1) & (kind == 2)
    to_j = opp & (b == j[g])
    hit = (kind == 0) & (hp > 0) & opp

    def earliest(e, k):
        p = e & (delta > 0)
        out = np.full((len(q), 10), 999)
        np.minimum.at(out, (g[p], k[p]), delta[p])
        return out

    def last(e, k):
        p = e & (delta <= 0)
        out = np.full((len(q), 10), -999)
        np.maximum.at(out, (g[p], k[p]), delta[p])
        return out

    fired = earliest(shot, a)
    death = earliest((kind == 1) & (b >= 0), b)
    wound = earliest(hit & to_j, a)
    killed = earliest((kind == 1) & to_j, a)
    take = earliest(hit & (a == j[g]), b)
    reply = earliest((kind == 1) & (a == j[g]) & opp, b)
    t["dealt"] = last(hit & to_j, a)
    t["exposed"] = last(hit & (a == j[g]), b)
    t["shots"] = last(shot, a)
    t["reload_now"] = t["cur"][q, i, 9] > 0
    np.testing.assert_array_equal(fired[q, i].clip(max=65), t["next_shot"].clip(max=65))
    n = q[:, None]
    actor = wound.argmin(1)
    lag = wound[q, actor]
    unique = (wound == lag[:, None]).sum(1) == 1
    shared = unique & (lag <= 64) & (actor != i)
    handoff = shared & (lag < fired[q, i])
    remain = death[q, actor] > 128
    before = t["shots"][q, actor] < -15
    timely = (lag >= 32) & (fired[q, actor] >= 32) & (fired[q, actor] <= lag)
    named = actor[:, None] == s

    def who(e):
        ret = named & e[:, None]
        assert not (ret & ~t["legal"]).any()
        return ret

    finish = killed[q, actor]
    y = dict(
        take=who(handoff),
        next=who(shared),
        fresh=who(handoff & before),
        later=who(shared & timely),
        alive=who(handoff & remain),
        conversion=who(handoff & (finish <= 128) & remain),
        both_live=who(handoff & remain & (death[q, i] > 128)),
    )
    # Unique subsequent discharge, even if unrelated to J.
    fire = fired[n, s]
    nxt = fire.min(1)
    first = fire == nxt[:, None]
    late = (lag >= 16) & (fired[q, actor] >= 16) & (fired[q, actor] <= lag)
    y["wait"] = who(handoff & late)
    y["cover"] = who(shared & late)
    y["shot"] = first & t["legal"] & (first.sum(1) == 1)[:, None] & (nxt[:, None] <= 64)
    # If J kills I, which teammate kills J and survives?
    answer = killed[n, s]
    y["trade"] = (answer > reply[q, i, None]) & (answer <= 128) & t["legal"] & (death[n, s] > 128)
    assert np.all(y["trade"].sum(1) <= 1)
    race = (np.minimum(fire, wound[n, s]) < fired[q, i, None]) & (np.minimum(fire, wound[n, s]) <= 64) & t["legal"]
    assert not (y["take"] & ~race).any()
    t.update(
        race=race,
        actor=actor,
        lag=lag,
        fired=fired,
        dead=death,
        killed=killed,
        reply=reply,
        take=handoff,
        helped=shared,
        winner=t["win"],
        exchanged=take[q, i] <= 64,
    )
    t["any"] = {
        "any_hit": (t["ally"] & (wound <= 64)).any(1),
        "any_fire": (t["ally"] & (fired <= 64)).any(1),
        "refire": fired[q, i] <= 64,
    }
    t["single"] = {
        "lost": death[q, i] <= 128,
        "enemy_lost": death[q, j] <= 128,
        "return": take[q, i] <= 64,
        "repeat": (actor == i) & unique & (lag <= 64),
        "win": t["win"],
    }
    return y


def body(x, z, duck):
    a = x[..., :3].copy()
    a[..., 2] += z - duck * x[..., 11]
    return a


def projected(t):
    # Probe present and prior wall + smoke geometry and clip velocity
    # continuations against static walls. Project neither yaw nor smoke.
    q, j = t["q"], t["j"]
    n = len(j)
    base = t["frame"]
    frames = pd.concat([base.assign(seconds=t["clock"]), base.assign(seconds=t["clock"] - 0.125)], ignore_index=True)
    smoke = clouds(frames)
    x = t["cur"]
    past = t["last_pose"]
    shoulder = body(x, 45, 14)
    eye = body(x, 64, 18)
    peye = body(past, 64, 18)
    pshoulder = body(past, 45, 14)
    delta = x[..., :3] - past[..., :3]
    delta *= 32 / norm(delta).clip(min=32)[..., None]
    v = t["ally"].copy()
    v[q, t["i"]] = True
    paths = {"old": 0, "view": 0, "ahead": 1, "later": 3, "back": -1, "back_far": -3, "solo": 3, "only_j": 3}
    result = {k: np.zeros((n, 10), bool) for k in paths}
    for name, idx in base.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        local, k = np.where(v[idx])
        r = idx[local]
        target = j[r]

        def step(a, b, change, scene=scene):
            use = clear(scene, a, a + change) & clear(scene, b, b + change)
            return change * use[:, None]

        for key, h in paths.items():
            if key == "old":
                a = peye[r, k]
                b = pshoulder[r, target]
                c = peye[r, target]
            else:
                a = eye[r, k].copy()
                c = eye[r, target].copy()
                b = shoulder[r, target].copy()
                if h and key != "only_j":
                    a += step(a, shoulder[r, k], h * delta[r, k])
                if h and key != "solo":
                    shift = step(c, b, h * delta[r, target])
                    b += shift
                    c += shift
            sight = clear(scene, a, b) | clear(scene, a, c)
            which = r + n if key == "old" else r
            result[key][r, k] = sight & ~obscured(smoke, which, a, b)
        del scene, mesh, tri
    return result


def features(t, lane):
    x = t["cur"]
    y = t["last_pose"]
    j = t["j"]
    q = t["q"]
    viable = t["ally"]
    rows, k = np.where(viable)
    a, b = t["i"][rows], j[rows]
    # Flat K's own state with I and J always known at the read.
    who = [a, b, k]
    w = x[rows[:, None], np.column_stack(who)]
    hp = w[:, :, 5] / 100
    flash = w[:, :, 14].clip(0, 1)
    reload = w[:, :, 9]
    ammo = w[:, :, 8].clip(0, 35)
    ready = (ammo > 0) & ~(reload > 0) & (flash == 0)
    value = w[:, :, 7] / 4000
    s = t["live"]
    count = t["recent"][:, 8:].sum(1)
    capacity = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] == 0)
    own = np.arange(10) // 5 == t["i"][:, None] // 5

    def side(mask):
        return np.c_[
            mask.sum(1),
            np.sum(mask * x[:, :, 5] / 100, 1),
            np.sum(mask * x[:, :, 7] / 4000, 1),
            np.sum(mask * capacity, 1),
            np.sum(mask * count, 1),
        ]

    diff = w[:, 0, :3] - w[:, 2, :3]
    friend = np.exp(-norm(diff) / 480)
    state = np.c_[
        np.ones(len(q)), t["clock"] / 100, t["age"] / 64, t["i"] // 5, t["harm"] / 100, side(s & own), side(s & ~own)
    ]
    equip = np.c_[
        state[rows],
        hp,
        flash,
        value,
        w[:, :, 6] / 100,
        w[:, :, 10],
        ready,
        ammo / 30,
        ammo == 0,
        ammo <= 3,
        reload,
        friend,
    ]

    def aim(source):
        theta = degrees(source)
        error = theta[q[:, None], :, j[:, None]].reshape(len(j), 10)
        opposite = theta[q, j, :]
        reach = np.exp(-norm(source[:, :, :3] - source[q, j, None, :3]) / 700)
        return np.exp(-error / 10), np.exp(-opposite / 10), reach, error

    face, threat, reach, theta = aim(x)
    pf, pt, prior, _ = aim(y)
    eye = lane["view"]

    def local(table):
        return table[rows, k]

    def original(table):
        return table[rows, a]

    c = local(face)
    e = local(eye)
    d = local(reach)
    back = local(threat)
    f = original(face)
    g = original(eye)
    y0 = x[rows, a, :2] - x[rows, b, :2]
    y1 = x[rows, k, :2] - x[rows, b, :2]
    cross = 1 - (y0 * y1).sum(1) / (norm(y0) * norm(y1)).clip(min=1)
    best = np.where(viable, face * eye, 0.0).max(1)[rows]
    claim = face * eye
    meet = np.c_[
        d,
        c,
        back,
        d * c,
        d * back,
        f,
        original(threat),
        original(reach),
        cross,
        c * f,
        c * ready[:, 2],
        back * ready[:, 1],
        c * friend,
        face[rows, k] ** 3,
        local(theta) < 25,
        original(theta) < 25,
        (theta[rows, k] < 5),
        np.where(viable, face, 0).max(1)[rows],
    ]
    geometry = np.c_[
        e,
        g,
        e * d,
        e * back,
        e * back * c,
        c * e,
        c**3 * e,
        e * c * ready[:, 2],
        e * f,
        g * f,
        g * f**3,
        g * original(threat),
        g * e,
        e * c * f * g,
        e * c * cross,
        t["forward"][rows] / 4,
        best,
        e * c >= best,
        claim[rows].sum(1),
    ]
    core = np.c_[equip, meet, geometry]
    old_shot = t["recent"][:, :8].sum(1)

    def meter(sh):
        m = sh.sum(1)
        age = np.where(sh, np.arange(7, -1, -1), 8).min(1)
        return m, m == 0, age / 8, age < 3

    current = t["recent"][:, 8:]
    count_i, stop, age_i, last_i = meter(current[rows, :, a])
    np.testing.assert_array_equal(t["stop"][rows], stop)
    count_k, quiet, age_k, last_k = meter(current[rows, :, k])
    current_hit = t["dealt"] > -8
    recent = t["shots"][rows, k] >= -15
    wait = t["gap"][rows] - age_i * 8
    soon = (wait <= 3) & ~stop
    activity = np.c_[
        count_i,
        stop,
        age_i,
        last_i,
        t["gap"][rows] / 6,
        t["over"][rows] / 8,
        soon,
        count_k,
        quiet,
        age_k,
        last_k,
        recent,
        local(old_shot),
        count[rows, b],
        local(current_hit),
        original(current_hit),
        local(t["dealt"]) >= -16,
        local(t["exposed"]) >= -16,
        original(t["exposed"]) >= -16,
        e * c * recent,
        e * c * ~quiet,
        e * c * count_k,
        e * ~quiet,
        c * ~quiet,
        e * back * ~quiet,
        c * f * e * g * stop,
        c * e * stop,
        stop * e * ~quiet,
        f * g * stop,
        c * e * soon,
        soon * f * g,
        c * e * last_k,
        e * back * stop,
        back * ~quiet,
    ]
    trigger = np.c_[
        count_k,
        quiet,
        age_k,
        last_k,
        recent,
        local(old_shot),
        count[rows, b],
        local(current_hit),
        original(current_hit),
        e * c * recent,
        e * c * ~quiet,
        e * c * count_k,
        e * ~quiet,
        c * ~quiet,
        e * back * ~quiet,
    ]
    simple = np.c_[core, activity]

    def change(source, pre_face, pre_threat, pre_reach):
        motion = norm(x[:, :, :2] - source[:, :, :2]).clip(0, 60) / 30
        turn = abs(wrap(x[:, :, 3] - source[:, :, 3])).clip(0, 60) / 45
        dif = c - local(pre_face)
        rise = (c > 0.25) & (local(pre_face) < 0.25)
        new = e & ~local(lane["old"])
        loss = ~g & original(lane["old"])
        return np.c_[
            dif,
            rise,
            dif * e,
            e * rise,
            e * rise * stop,
            c * new * stop,
            c * e * loss,
            e * c * (f - original(pre_face)),
            new,
            new * c,
            new * back,
            new * ~quiet,
            loss,
            c * loss,
            back - local(pre_threat),
            local(pre_reach) - d,
            local(motion),
            original(motion),
            motion[rows, b],
            local(turn),
            original(turn),
            turn[rows, b],
            original(turn) * c * e,
            c * e * local(motion),
            local(motion) * new,
            stop * new,
            e * local(turn),
            e * local(pre_face),
        ]

    dynamic = change(y, pf, pt, prior)
    ids = np.where(viable, np.arange(10), 99)
    relative = (ids[rows] - k[:, None] - 1) % 10
    peer = np.where(viable[rows], relative, 99).argmin(1)
    grid = np.full(viable.shape, -1)
    grid[rows, k] = np.arange(len(k))
    permute = grid[rows, peer]
    assert permute.min() >= 0
    np.testing.assert_array_equal(np.sort(permute), np.arange(len(k)))
    movement = np.c_[simple, dynamic]

    def future(probe):
        w = local(lane[probe])
        lost = ~original(lane[probe])
        opened = w & ~e
        return np.c_[
            w,
            w * c,
            w * back,
            w * c * ~quiet,
            w * stop,
            w * c * stop,
            opened * c,
            opened * back,
            opened * stop,
            lost,
            lost * c * w,
            lost * c * w * stop,
            w * c * f * g,
        ]

    lead = np.c_[future("ahead"), future("later")]
    t.update(
        exposure=eye,
        ax=theta,
        offer=lane["later"],
        reveal=lane["later"] & ~eye,
        old_view=lane["old"],
        back_view=lane["back_far"],
    )
    return (
        rows,
        k,
        dict(
            gear=equip,
            facing=np.c_[equip, meet],
            static=core,
            helper=np.c_[core, trigger],
            pause=np.c_[core, stop, stop * e, stop * c, stop * e * c],
            clock=simple,
            swing=movement,
            wrong=np.c_[simple, dynamic[permute]],
            forward=np.c_[movement, lead],
            backward=np.c_[movement, future("back"), future("back_far")],
            swap=np.c_[movement, lead[permute]],
            solo=np.c_[movement, future("solo")],
            target=np.c_[movement, future("only_j")],
        ),
    )


def fit(t, y, rows, k, forms):
    # Independent player estimates grouped into one competing forecast.
    # Every anchor contributes once to reported scores.
    b = k % 5
    names = list(y)
    targets = np.column_stack([v[rows, b] for v in y.values()]).astype(float)
    count = t["legal"].sum(1)
    single = np.column_stack(list(t["single"].values())).astype(float)
    output = {key: {} for key in t["folds"]}
    group = t["group"][rows]
    keep = np.ones(len(rows), bool)
    act = targets[:, names.index("next")] > 0
    overtake = t["race"][rows, b]
    side_targets = np.column_stack([targets, single[rows], overtake])
    m = len(names)

    def join(p):
        out = np.zeros((len(t["r"]), 5, p.shape[1]))
        out[rows, b] = p.clip(0, 1)
        out /= out.sum(1, keepdims=True).clip(min=1)
        return {name: out[:, :, h] for h, name in enumerate(names)}

    for model, x in forms.items():
        assert np.isfinite(x).all()
        fitted = ridge(x, side_targets, keep, group, t["folds"], 24, True)
        for panel, p in fitted.items():
            result = join(p[:, :m])
            for h, name in enumerate(t["single"]):
                avg = np.bincount(rows, weights=p[:, m + h]) / count
                result[name] = avg.clip(0, 1)[:, None]
            output[panel][model] = result
        # Decompose probability into who next hits J and whether the
        # hit precedes I's next shot. Outcome only conditions training.
        if model not in ["static", "clock", "swing", "forward", "swap", "backward"]:
            continue
        columns = [keys for keys in names if keys not in ["next", "shot", "trade", "cover", "later"]]
        cond = ridge(x, targets[:, [names.index(a) for a in columns]], act, group, t["folds"], 40, True)
        for panel, p in cond.items():
            event = output[panel][model]["next"]
            result = {}
            for h, name in enumerate(columns):
                group_prob = np.zeros_like(event)
                group_prob[rows, b] = p[:, h].clip(0, 1)
                result[name] = event * group_prob
            output[panel]["stage_" + model] = result
        if model not in ["clock", "forward"]:
            continue
        fire = ridge(x, targets[:, [names.index(a) for a in columns]], overtake, group, t["folds"], 40, True)
        for panel, p in fire.items():
            result = {}
            for h, name in enumerate(columns):
                prob = np.zeros((len(count), 5))
                prob[rows, b] = p[:, h].clip(0, 1) * fitted[panel][:, -1].clip(0, 1)
                prob /= prob.sum(1, keepdims=True).clip(min=1)
                result[name] = prob
            output[panel]["race_" + model] = result
    return output


def loss(y, p):
    b = ((y - p) ** 2).sum(1)
    if p.shape[1] > 1:
        b += (y.sum(1) - p.sum(1)) ** 2
    return b


def evaluate(t, y, bank):
    q = t["q"]
    frame = t["frame"]
    subs = dict(
        all=q,
        stopped=q[t["stop"]],
        active=q[~t["stop"]],
        first=alerts(t, 0, q >= 0, 1 / (1 + t["age"])),
        one=q[np.unique(t["u"], return_index=True)[1]],
        multiple=q[t["legal"].sum(1) > 1],
        seen=q[(t["exposure"] & t["ally"]).any(1)],
        hidden=q[~(t["exposure"] & t["ally"]).any(1)],
    )
    rows = []
    pairs = [
        ("facing", "gear"),
        ("static", "facing"),
        ("pause", "static"),
        ("clock", "static"),
        ("clock", "pause"),
        ("clock", "helper"),
        ("swing", "clock"),
        ("swing", "wrong"),
        ("forward", "swing"),
        ("forward", "backward"),
        ("forward", "swap"),
        ("forward", "solo"),
        ("forward", "target"),
        ("forward", "static"),
        ("stage_swing", "swing"),
        ("stage_forward", "forward"),
        ("stage_forward", "stage_clock"),
        ("stage_forward", "stage_static"),
        ("stage_forward", "stage_swap"),
        ("stage_forward", "stage_backward"),
        ("race_forward", "stage_forward"),
        ("race_forward", "race_clock"),
    ]
    for split, models in bank.items():
        for a, b in pairs:
            for key, truth in y.items():
                if key not in models[a] or key not in models[b]:
                    continue
                if split != "strict" and key not in ["take", "next", "conversion", "win", "cover"]:
                    continue
                if key not in ["take", "next", "cover"] and b in ["solo", "target", "wrong", "backward", "swap"]:
                    continue
                p = models[a][key]
                r = models[b][key]
                la = loss(truth, p)
                lb = loss(truth, r)
                for title, idx in subs.items():
                    if title != "all" and (
                        (a, b)
                        not in [
                            ("swing", "clock"),
                            ("forward", "static"),
                            ("stage_forward", "forward"),
                            ("clock", "static"),
                            ("forward", "swing"),
                            ("stage_forward", "stage_clock"),
                        ]
                        or split != "strict"
                        or key not in ["take", "next", "cover"]
                    ):
                        continue
                    success = truth[idx].sum(1)
                    e = int(success.sum())
                    picked = old = np.nan
                    if truth.shape[1] > 1:
                        valid = t["legal"][idx]
                        picked = int(truth[idx, np.where(valid, p[idx], -1).argmax(1)].sum())
                        old = int(truth[idx, np.where(valid, r[idx], -1).argmax(1)].sum())
                    gain = lb[idx] - la[idx]
                    rows.append(
                        dict(
                            test=key,
                            subset=title,
                            split=split,
                            model=a,
                            ref=b,
                            n=len(idx),
                            events=e,
                            rate=success.mean(),
                            expected=p[idx].sum(1).mean(),
                            named=picked,
                            previous=old,
                            err=la[idx].mean(),
                            prev=lb[idx].mean(),
                            gain=gain.mean(),
                            **stats(frame.iloc[idx], gain),
                        )
                    )
    return pd.DataFrame(rows)


def calls(t, y, bank):
    pred = bank["strict"]
    rows = []
    for key, thresholds in [("take", [0.1, 0.2, 0.35]), ("next", [0.2, 0.35, 0.5]), ("cover", [0.1, 0.2])]:
        for model, out in pred.items():
            if key not in out or model not in ["clock", "static", "swing", "forward", "stage_forward", "race_forward"]:
                continue
            p = out[key]
            chosen = np.where(t["legal"], p, -1).argmax(1)
            scores = p.max(1)
            hits = y[key][t["q"], chosen]
            for level in thresholds:
                for label, mask in [("alert", t["q"] >= 0), ("pause_alert", t["stop"])]:
                    if label == "pause_alert" and key != "take":
                        continue
                    idx = alerts(t, 0, (scores >= level) & mask, scores)
                    if not len(idx):
                        continue
                    good = idx[hits[idx]]
                    at = t["actor"][good]
                    early = t["fired"][good, at]
                    lead = t["lag"][good]
                    successful = early <= lead
                    rates = hits[idx] - scores[idx]
                    info = stats(t["frame"].iloc[idx], rates)
                    rows.append(
                        dict(
                            test=key,
                            model=model,
                            ref="estimate",
                            split="strict",
                            subset=label,
                            level=level,
                            n=len(idx),
                            events=len(good),
                            rate=hits[idx].mean(),
                            expected=scores[idx].mean(),
                            gain=rates.mean(),
                            wrong=(~hits[idx] & y[key][idx].any(1)).sum(),
                            median=np.median(lead) / 64 if len(good) else np.nan,
                            before16=(successful & (early >= 16)).sum(),
                            before32=(successful & (early >= 32)).sum(),
                            safe=(t["dead"][good, at] > 128).sum(),
                            won=t["win"][good].sum(),
                            **info,
                        )
                    )
    return pd.DataFrame(rows)


def diagnostics(t, y):
    # Rates conditional only on replay state, then a small matched
    # comparison on projected movement with no open ally line now.
    q = t["q"]
    seen = (t["exposure"] & t["ally"]).any(1)
    incoming = (t["offer"] & t["ally"]).any(1)
    reverse = (t["back_view"] & t["ally"]).any(1)
    active = t["stop"]
    leading = np.where(t["ally"], t["ax"], 190).argmin(1)
    aimed = t["ax"][q, leading] < 25
    tasks = {k: y[k].any(1) for k in ["take", "next", "conversion", "cover", "both_live", "wait", "trade"]}
    tasks.update(t["single"])
    tasks.update(t["any"])
    rows = []
    for label, mask in [
        ("all", q >= 0),
        ("open", seen),
        ("advance", ~seen & incoming),
        ("back", ~seen & reverse),
        ("blocked", ~seen & ~incoming),
        ("aimed", ~seen & aimed),
        ("primary", t["take"]),
    ]:
        for name, subset in [("stopped", active), ("running", ~active)]:
            idx = mask & subset
            for task, value in tasks.items():
                rows.append(
                    dict(
                        test=task,
                        model=name,
                        subset=label,
                        split="descriptive",
                        n=idx.sum(),
                        events=value[idx].sum(),
                        rate=value[idx].mean() if idx.any() else np.nan,
                    )
                )
    # Exact cells controlling recent fire, alignment, I's present
    # access, target health and I's activity on this same read.
    idx = ~seen
    ready = (t["cur"][q, leading, 8] > 0) & (t["cur"][q, leading, 9] == 0)
    active_i = t["exposure"][q, t["i"]]
    recent = (t["ally"] & (t["shots"] >= -15)).any(1)
    low = t["cur"][q, t["j"], 5] < 40
    cell = np.c_[active, ready, active_i, recent, low, np.digitize(t["ax"][q, leading], [10, 25, 60])][idx]
    rows.extend(strata(t, idx, cell, tasks, [("forward", incoming), ("reverse", reverse)]))
    # Distinguish the time available before I resumes fire from the
    # simple probability of a second teammate ever engaging J.
    near_i = t["ax"][q, t["i"]] < 15
    loaded = (t["cur"][q, t["i"], 8] > 0) & (t["cur"][q, t["i"], 9] == 0)
    alt = np.c_[
        seen, incoming, active_i, near_i, loaded, recent, low, t["age"] > 32, np.digitize(t["ax"][q, leading], [10, 35])
    ]
    rows.extend(strata(t, q >= 0, alt, tasks, [("interruption", active)]))
    # Same-actor check. Among cases with a projected but no current
    # line, does the very teammate projected to open it make the hit?
    for title, probe in [("forward", t["offer"]), ("reverse", t["back_view"])]:
        eligible = probe & t["ally"]
        m = (~seen) & eligible.any(1)
        candidate = np.where(eligible, t["ax"], 190).argmin(1) % 5
        alt = np.where(t["legal"], t["ax"][q[:, None], t["s"]], 190).argmin(1)
        for target in ["take", "next", "cover"]:
            x = y[target][q, candidate]
            other = y[target][q, alt]
            delta = x.astype(int) - other
            first = alerts(t, 0, m, -t["ax"][q, candidate + t["i"] // 5 * 5])
            for label, sel in [("actor", q[m]), ("actor_first", first), ("actor_pause", q[m & active])]:
                rows.append(
                    dict(
                        model=title,
                        ref="best_aim",
                        test=target,
                        split="descriptive",
                        subset=label,
                        n=len(sel),
                        events=x[sel].sum(),
                        previous=other[sel].sum(),
                        rate=x[sel].mean(),
                        expected=other[sel].mean(),
                        gain=delta[sel].mean(),
                        **stats(t["frame"].iloc[sel], delta[sel]),
                    )
                )
    return pd.DataFrame(rows)


def strata(t, idx, cell, tasks, contrasts):
    rows = []
    source = pd.factorize(pd.MultiIndex.from_arrays(cell.T))[0]
    n = source.max() + 1
    series = pd.factorize(t["frame"].series[idx])[0]
    m = series.max() + 1
    rng = np.random.default_rng(834)
    w = np.vstack([np.ones(m), rng.multinomial(m, np.ones(m) / m, 2000)])

    def counts(values):
        a = np.zeros((m, n))
        np.add.at(a, (series, source), values)
        return w @ a

    for name, direction in contrasts:
        take = direction[idx]
        yes, no = counts(take), counts(~take)
        denom = (yes + no).clip(min=1)
        effective = (yes * no / denom).sum(1)
        valid = (yes[0] * no[0] > 0)[source]
        for key, s in tasks.items():
            a = (counts(take & s[idx]) * no / denom).sum(1) / effective
            b = (counts(~take & s[idx]) * yes / denom).sum(1) / effective
            interval = np.quantile(a - b, [0.025, 0.975])
            rows.append(
                dict(
                    test=key,
                    model=name,
                    ref="unchanged",
                    subset="matched",
                    split="descriptive",
                    n=valid.sum(),
                    opened=(valid & take).sum(),
                    rate=a[0],
                    expected=b[0],
                    gain=a[0] - b[0],
                    series_low=interval[0],
                    series_high=interval[1],
                )
            )
    return rows


def examples(t, y, bank):
    q = t["q"]
    pred = bank["strict"]
    for key, mask in [
        ("take", t["stop"]),
        ("next", ~(t["ally"] & t["exposure"]).any(1)),
        ("cover", ~(t["ally"] & t["exposure"]).any(1)),
    ]:
        model = "stage_forward" if key == "take" else "forward"
        score = pred[model][key]
        side = score.argmax(1)
        choice = t["s"][q, side]
        p = score.max(1)
        yes = y[key][q, side]
        idx = alerts(t, 0, mask & (p >= 0.1), p)
        base = "stage_clock" if key == "take" else "clock"
        c = pred[base][key][q, side]
        for hit in [True, False]:
            sel = idx[yes[idx] == hit]
            for r in sel[np.argsort((c - p)[sel])[:3]]:
                h = choice[r]
                a = t["i"][r]
                j = t["j"][r]
                f = t["frame"].iloc[r]
                print(
                    key,
                    hit,
                    f["demo"],
                    f["round"],
                    "r/tick",
                    t["r"][r],
                    t["tick"][r],
                    "I/K/J",
                    slot(a),
                    slot(h),
                    slot(j),
                    "take",
                    pred["stage_forward"]["take"][r, h % 5].round(3),
                    "old/new",
                    c[r].round(3),
                    p[r].round(3),
                    "stop",
                    int(t["stop"][r]),
                    "wound",
                    t["wound"][r],
                    "LOS/next",
                    int(t["exposure"][r, h]),
                    int(t["offer"][r, h]),
                    "lag",
                    t["lag"][r],
                    "actor",
                    slot(t["actor"][r]) if t["lag"][r] < 999 else "-",
                    "shots",
                    t["fired"][r, a],
                    t["fired"][r, h],
                    "death I/K/J",
                    *t["dead"][r, [a, h, j]],
                    "finish",
                    t["killed"][r, h],
                    "win",
                    t["win"][r],
                )


def main():
    t = cohort()
    y = labels(t)
    lines = projected(t)
    rows, k, forms = features(t, lines)
    bank = fit(t, y, rows, k, forms)
    y.update({name: value[:, None] for name, value in t["single"].items()})
    table = pd.concat([evaluate(t, y, bank), calls(t, y, bank), diagnostics(t, y)], ignore_index=True)
    table.to_csv(OUT / "piedmontitecue.csv", index=False, float_format="%.9f")
    m = (table.test == "take") & (table.split == "strict") & (table.subset == "all")
    cols = ["model", "ref", "events", "n", "err", "prev", "gain", "series_low", "series_high"]
    print(table.loc[m, cols].round(6).to_string(index=False))
    examples(t, y, bank)


if __name__ == "__main__":
    main()
