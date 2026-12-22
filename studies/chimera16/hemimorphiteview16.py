"""Hemimorphite. Which quiet teammate is likely to take the next fight?

Development only. Use Garnet's fresh nonlethal opposing gun wound as
a team-wide landmark. Preplant at injury, wound victim, shooter and
at least one ally live, no one dies that tick. At the separate +32
tick update require no intervening deaths and an active round. Keep
all living teammates except the wounded player who have lost no HP
and fired no gun over the last 32 ticks and have no estimated screen
at sampled clocks from impact through decision (16-tick intervals).
An impact or a reported cue is not a verified player observation.

Primary, at injury, compare Full against Counts on Late. Forecast another full second of personal quiet
followed by taking opposing gun HP by four seconds. Quiet through
tick 63 forbids personal shots, positive HP taken or dealt and death.
At 64..256 receiving gun damage qualifies even if the helper shoots
first after that quiet period. No selection on later quiet. Short rounds
are terminal. Fight allows dealing damage instead. Opened requires
taking it first. Fall adds death from any cause by the deadline. Trade
adds a live ally killing the helper's gun killer within 96 ticks, by
deadline. Won refers to the wounded side. Each row is one helper at
one wound, including repeat episodes and shared round outcomes.

All inputs from public counts, shared friendly states, static rays,
smoke and flash proxies, anonymous screen and estimated sound flags.
Scorodite's half-second anonymous sectors use step and gun reports,
1100/2000 unit radii and same-channel friendly suppression. No enemy
name, location, equipment, damage attribution or future signal is
supplied to the model. The shooter identity at impact is used
only to define the injury cohort. Visibility does
not imply perception. This study cannot show intent or causality.

Plain uses Garnet friendly state, team screen summaries, equipment,
movement and spacing. Base adds group sound occupancy and current
ray lengths in 24 horizontal directions through 960 units with active
smoke ellipsoids. Counts adds the helper's step and gun activity.
Aim adds azimuths relative to the player's yaw, movement, and injured
teammate. Full adds projected visibility along the current trajectory
and toward each sector. Extend the most recent quarter second of motion
threefold horizontally, capped at 192 units, stopping 12 units before
walls. This approximation omits stairs, acceleration, changing smoke
and doors. No_dir keeps projection, omits sector directions. Prior
substitutes half-second-old yaw for gaze terms. Reverse projects
backwards. Old uses sectors from the preceding half second. Wrong
substitutes another eligible live teammate's sectors if available,
including teammates shooting. Wall removes smoke from the new lane
probe only. Gun and Step each add a single helper channel to Base.

Refit at each age and split. Use clipped ridge with penalty 30,
unpenalized intercept, no feature standardization. Role preserves the
expected count from Counts while moving shares toward Full. Chain
models Wait times conditional probabilities given Wait. Timing first
predicts Wait, then Fight given Wait, then consequences of an early
action, a delayed Fight, or neither. Fit each consequence on training
rows in that branch with penalty 60, or 30 for Timing30. At inference
weight the three branches by predicted probabilities. Consequences
are separate clipped regressions and need not define a joint law.
Direct60 changes just the direct ridge penalty. Timing_counts and
Timing_wrong refit the same sequence with their respective inputs.
Other than the primary, all comparisons and cuts are exploratory.

Strict excludes teams, event and map, Teams excludes teams and event,
Maps only map. Series bootstrap holds fits fixed. First includes all
eligible helpers at the first eligible injury in a round. Alerts use
the first threshold crossing per round, then highest probability,
then original order. Lead is median seconds to qualifying gun damage
on hits, First_action to the first personal shot, HP change, damage
dealt or death. Two counts hits with two seconds to that first action.
Rush counts misses from an action before the first second. Calibration
groups all helper risks by lower-inclusive probability bins.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from apatiteview16 import cosine, wrap
from camelliaview16 import first
from dahliaview16 import norm
from epidotecue16 import angle, eye
from exactbridge16 import partners
from history16 import OUT
from peonycue16 import slot
from rotateroute16 import bootstrap
from scoroditeview16 import listen, load
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from varisciteview16 import ridge


def boundaries(d, z, b, raw, fall, age):
    sel = z["age"] == age
    q = {k: a[sel] for k, a in z.items()}
    h, m = np.where(q["live"])
    r = q["r"][h]
    tick = q["tick"][h] + age
    v = q["v"][h]
    j = m + 5 * q["side"][h]
    col = q["ids"][h]
    x = b["x"]

    def at(offset):
        return x[col, np.searchsorted(b["off"], offset), j]

    before, now = at(age - 32), at(age)
    assert (now[:, 5] > 0).all() and (before[:, 5] > 0).all()
    screen = []
    for offset in range(0, age + 1, 16):
        rows = z["age"] == offset
        idx = pd.Index(z["ids"][rows]).get_indexer(q["ids"])
        assert idx.min() >= 0
        view = z["screen"][rows][idx]
        screen.append(np.c_[view[h, m], view[h, v % 5], view[h].sum(1)])
    view = np.stack(screen, 1)
    rr, tt, src, dst, gun, kind, amount = raw.astype("i8").T
    hp = (kind == 0) & (dst >= 0) & (amount > 0)
    battle = hp & (src >= 0) & (gun == 1) & (dst // 5 != src // 5)
    shot = (kind == 2) & (gun == 1) & (src >= 0)
    key = (r * 10 + j) * 10**7 + tick

    def lookup(which, who):
        seq = np.sort(((rr * 10 + who) * 10**7 + tt)[which])
        ndx = np.searchsorted(seq, key + 1)
        later = np.minimum(999, np.r_[seq, 10**15][ndx] - key)
        old = ndx - np.searchsorted(seq, key - 31)
        return later, old

    fire, shots = lookup(shot, src)
    hurt, taken = lookup(hp, dst)
    lost, _ = lookup(battle, dst)
    hit, _ = lookup(battle, src)
    hp_out, _ = lookup(hp & (src >= 0), src)
    death = fall[r, j] - tick
    assert (death > 0).all() and (fire > 0).all()
    quiet = (shots == 0) & (taken == 0) & (before[:, 5] == now[:, 5]) & (view[:, :, 0].sum(1) == 0)
    lead = np.minimum.reduce([fire, hurt, hp_out, death])
    wait = lead >= 64
    late = wait & (lost <= 256)
    assert (lost[late] >= 64).all()
    fire_dead = (kind == 1) & (dst >= 0) & (src >= 0) & (gun == 1) & (src // 5 != dst // 5)
    who = np.full_like(fall, -1)
    who[rr[fire_dead], dst[fire_dead]] = src[fire_dead]
    killer = who[r, j]
    other = who[r, killer]
    revenge = fall[r, killer] - tick
    trade = (
        (killer >= 0)
        & (other >= 0)
        & (other != j)
        & (revenge > death)
        & (revenge <= np.minimum(256, death + 96))
        & (fall[r, other] > revenge + tick)
    )
    labels = dict(
        wait=wait,
        late=late,
        fight=wait & (np.minimum(lost, hit) <= 256),
        opened=late & (lost < hit),
        fall=late & (death <= 256),
        trade=late & trade,
        death=death <= 256,
        survive=late & (death > 256),
        win=q["win"][h].astype(bool),
        victim=fall[r, v] - tick > 256,
    )
    assert not (labels["trade"] & ~labels["fall"]).any()
    print("opportunities", age, quiet.sum(), {k: a[quiet].sum() for k, a in labels.items()}, flush=True)
    future = dict(lag=lost, hit=hit, lead=lead, death=death, fire=fire)
    n = np.flatnonzero(quiet)
    rows = dict(h=h, m=m, r=r, tick=tick, j=j, v=v, col=col, view=view[:, :, 1:].reshape(len(r), -1), **future)
    t = {k: a[n] for k, a in rows.items()}
    t["age"] = age
    return t, q, {k: a[n] for k, a in labels.items()}


def sound(b, raw, q, t, age):
    report = listen(b, raw, q["ids"], age)
    occ = norm(report) > 1e-5
    present = occ.any(-1)
    idx = occ.argmax(-1)
    last = np.take_along_axis(report, idx[..., None, None], axis=-2)[..., 0, :]
    sample = b["x"][q["ids"], np.searchsorted(b["off"], age)]
    slots = 5 * q["side"][:, None] + np.arange(5)
    yaw = sample[np.arange(len(slots))[:, None], slots, 3]
    bearing = yaw[..., None] + 30 * np.rint(wrap(angle(last) - yaw[..., None]) / 30)
    active = present & (sample[np.arange(len(slots))[:, None], slots, 5, None] > 0)
    return dict(bearing=bearing, active=active, volume=occ.sum(-1), last=idx)


def rooms(d, t, b):
    # Sweep 24 horizontal rays at the current eye height. Extrapolate
    # 3/4 second from the last 16 ticks. Clamp movement at walls.
    frame = d.iloc[t["r"]].reset_index(drop=True)
    age = t["age"]
    frame["seconds"] = (t["tick"] - b["start"][t["col"]]) / 64
    cloud = clouds(frame)
    x = b["x"]

    def at(offset, person):
        return x[t["col"], np.searchsorted(b["off"], offset), person]

    now = at(age, t["j"])
    prev = at(age - 16, t["j"])
    origin = eye(now)
    delta = origin - eye(prev)
    delta[:, 2] = 0
    travel = delta * 3
    travel *= 192 / norm(travel).clip(192)[:, None]
    target = eye(at(age, t["v"]))
    ring = np.arange(24) * 15
    direction = np.stack([cosine(ring), np.sin(np.deg2rad(ring)), np.zeros(24)], 1)
    sight = np.zeros((len(now), 3, 24), float)
    wall = np.zeros_like(sight)
    other = np.zeros((len(now), 3, 4))

    def along(scene, from_, towards):
        return scene.run(
            np.ascontiguousarray(from_, dtype="f"), np.ascontiguousarray(towards, dtype="f"), query="DISTANCE"
        )

    for name, ix in frame.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        for k, sign in enumerate([0, 1, -1]):
            a = origin[ix]
            step = travel[ix] * sign
            if sign:
                stop = along(scene, a, step)
                scaled = np.where(norm(step) > 0, (stop - 12 / norm(step).clip(min=1)).clip(0, 1), 0)
                a = a + step * scaled[:, None]
            p = np.repeat(a, len(ring), axis=0)
            lines = np.tile(direction, (len(a), 1))
            free = along(scene, p, lines).clip(0, 960)
            endpoint = p + free[:, None] * lines
            smoke = obscured(cloud, np.repeat(ix, len(ring)), p, endpoint)
            wall[ix, k] = free.reshape(-1, len(ring)) / 960
            sight[ix, k] = (free * (~smoke)).reshape(-1, len(ring)) / 960
            close = clear(scene, a, target[ix]) & ~obscured(cloud, ix, a, target[ix])
            other[ix, k] = np.c_[
                close,
                norm(a - origin[ix]) / 192,
                np.exp(-norm(a - target[ix]) / 500),
                np.exp(-abs(wrap(angle(target[ix] - a) - now[ix, 3])) / 30),
            ]
        del mesh, scene, tri
    assert np.isfinite(wall).all() and np.isfinite(other).all()
    return ring, sight, wall, other


def features(d, t, q, b, raw):
    age = t["age"]
    h, m, j = t["h"], t["m"], t["j"]
    idx = t["col"]
    v = t["v"]

    def pose(who, offset):
        return b["x"][idx, np.searchsorted(b["off"], offset), who]

    all_friends = b["x"][idx[:, None], np.searchsorted(b["off"], age), 5 * (j[:, None] // 5) + np.arange(5)]
    friends = (all_friends[:, :, 5] > 0) & (np.arange(5) != m[:, None])
    helper = pose(j, age)
    old = pose(j, age - 16)
    prior = pose(j, age - 32)
    victim = pose(v, age)
    turn = wrap(helper[:, 3] - prior[:, 3])
    t["turn"] = turn
    motion = helper[:, :2] - old[:, :2]
    speed = norm(motion) / 64
    moved = angle(motion)
    toward = angle(victim[:, :2] - helper[:, :2])
    ear = sound(b, raw, q, t, age)
    oldear = sound(b, raw, q, t, age - 32)
    peer = q["peer"][h, m]
    current = ear["active"][h, m]
    cue = ear["bearing"][h, m]
    t.update(current=current, cue=wrap(cue - helper[:, 3, None]), hp=helper[:, 5], speed=speed)
    nearby = np.exp(-norm(all_friends[:, :, :3] - helper[:, None, :3]) / 500) * friends
    gear = np.c_[
        nearby.max(1),
        nearby.sum(1),
        ((all_friends[:, :, 5] / 100) * friends).sum(1),
        ((all_friends[:, :, 7] / 4000) * friends).sum(1),
        (nearby * cosine(all_friends[:, :, 3] - helper[:, 3, None])).max(1),
        (nearby * (all_friends[:, :, 8] > 0)).max(1),
        (nearby * (all_friends[:, :, 14] > 0)).max(1),
    ]
    active = ear["active"][h]
    overall = active.sum(1) / 5
    raw_state = np.c_[
        q["team"][h],
        q["actor"][h, m],
        t["view"],
        gear,
        abs(turn) / 90,
        norm(old[:, :2] - prior[:, :2]) / 64,
        speed * cosine(moved - helper[:, 3]),
        speed * cosine(moved - toward),
    ]
    assert (raw_state[:, 0] == 1).all()

    def soundsets(source, listener, head, which=None):
        on = source["active"][h, listener].copy()
        if which is not None:
            on &= np.arange(2) == which
        az = source["bearing"][h, listener]
        alignment = wrap(az - head[:, None])
        close = np.exp(-abs(alignment) / 30) * on
        facing = speed[:, None] * cosine(az - moved[:, None]) * on
        trust = cosine(az - toward[:, None]) * on
        vol = source["volume"][h, listener] * on / 4
        peak = source["last"][h, listener] * on / 4
        return np.c_[on, vol, peak], np.c_[close, cosine(alignment) * on, facing, trust]

    own, direct = soundsets(ear, m, helper[:, 3])
    _, rewind = soundsets(ear, m, prior[:, 3])
    shifted, other = soundsets(ear, peer, helper[:, 3])
    older, past = soundsets(oldear, m, helper[:, 3])
    ring, sight, wall, extra = rooms(d, t, b)

    def horizon(a, k):
        visible = a[:, k]
        forward = np.exp(-abs(wrap(ring - helper[:, 3, None])) / 30)
        along = np.exp(-abs(wrap(ring - moved[:, None])) / 30)
        return np.c_[
            extra[:, k],
            visible.mean(1),
            visible.max(1),
            (visible * forward).max(1),
            (visible * along).max(1) * speed,
            (visible * forward).sum(1) / 4,
            (visible * (1 - forward)).sum(1) / 24,
        ]

    here = horizon(sight, 0)
    approach = horizon(sight, 1)
    back = horizon(sight, 2)

    def lane(a, k, source, listener):
        v = a[:, k]
        flags = source["active"][h, listener]
        bearing = source["bearing"][h, listener]
        weight = np.exp(-abs(wrap(ring - bearing[:, :, None])) / 25) * flags[:, :, None]
        return np.c_[
            (v[:, None] * weight).max(2),
            ((v - a[:, 0])[:, None] * weight).max(2),
            ((a[:, 0] - v)[:, None] * weight).max(2),
        ]

    reach = lane(sight, 1, ear, m)
    base = np.c_[raw_state, overall, here]
    neutral = np.c_[base, own]
    full = np.c_[neutral, direct, approach, reach]
    step = np.c_[base, *soundsets(ear, m, helper[:, 3], 0), approach, reach[:, ::2]]
    gun = np.c_[base, *soundsets(ear, m, helper[:, 3], 1), approach, reach[:, 1::2]]
    t["opening"] = approach[:, 4] - here[:, 4]
    wrong = np.c_[base, shifted, other, approach, lane(sight, 1, ear, peer)]
    forms = dict(
        plain=raw_state,
        base=base,
        counts=neutral,
        aim=np.c_[neutral, direct],
        full=full,
        no_dir=np.c_[neutral, approach],
        prior=np.c_[neutral, rewind, approach, reach],
        wrong=wrong,
        old=np.c_[base, older, past, approach, lane(sight, 1, oldear, m)],
        reverse=np.c_[neutral, direct, back, lane(sight, 2, ear, m)],
        step=step,
        gun=gun,
        wall=np.c_[raw_state, overall, horizon(wall, 0), own, direct, horizon(wall, 1), lane(wall, 1, ear, m)],
    )
    assert all(np.isfinite(x).all() and np.all(x[:, 0] == 1) for x in forms.values())
    return forms


KEYS = ["late", "fight", "opened", "fall", "trade", "survive"]


def folds(d, r):
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, group = np.unique(demo, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[ix]]
    panel = dict(
        strict=list(partners(d, r[ix], 0, "both", True)),
        teams=list(partners(d, r[ix], 0, "both", False)),
        maps=[(arena != k, arena == k) for k in np.unique(arena)],
    )
    for cv in panel.values():
        np.testing.assert_array_equal(sum(b.astype(int) for a, b in cv), np.ones(len(ix)))
    return group, panel


def fit(d, t, y, forms):
    r = t["r"]
    group, panel = folds(d, r)
    p = {s: {} for s in panel}
    labels = list(y)
    all_rows = np.ones(len(r), bool)
    truth = np.column_stack(list(y.values())).astype(float)
    conditional = np.column_stack([y[k] for k in KEYS]).astype(float)
    for method, x in forms.items():
        cv = panel if method in ("full", "base", "counts", "wrong", "no_dir") else dict(strict=panel["strict"])
        raw = ridge(x, truth, all_rows, group, cv, 30, True)
        for s, q in raw.items():
            p[s][method] = dict(zip(labels, q.T.clip(0, 1), strict=True))
        if method in ("full", "counts", "wrong"):
            branch = ridge(x, conditional, y["wait"], group, cv, 30, True)
            for s, q in branch.items():
                wait = p[s][method]["wait"]
                p[s][method + "_chain"] = dict(zip(KEYS, q.T.clip(0, 1) * wait, strict=True))
    for forecasts in p.values():
        # Hold the total expected count fixed while reassigning among eligible players.
        # A convex correction toward one absorbs excess mass on a single helper.
        matched = {}
        g = t["h"]
        n = np.bincount(g)[g]
        for task in KEYS:
            u = forecasts["counts"][task]
            v = forecasts["full"][task]
            target = np.bincount(g, u)[g]
            actual = np.bincount(g, v)[g]
            shrink = v * (target / actual.clip(1e-9))
            expand = v + (1 - v) * ((target - actual) / (n - actual).clip(1e-9))
            matched[task] = np.where(target <= actual, shrink, expand)
            np.testing.assert_allclose(np.bincount(g, matched[task]), np.bincount(g, u), atol=1e-6)
        forecasts["role"] = matched
    return p


def evaluate(d, t, y, forecast, rows):
    r = t["r"]
    age = t["age"]
    firsts = first(r, t["tick"], np.zeros(len(r)), r >= 0)
    one = np.isin(t["h"], t["h"][firsts])
    scopes = dict(all=r >= 0, first=one)
    for split, p in forecast.items():
        for scope, use in scopes.items():
            ci = bootstrap(d, r[use])
            for task in list(y):
                truth = y[task][use]
                tests = [("full", "counts"), ("full", "base"), ("full", "wrong"), ("full", "no_dir")]
                if task in KEYS:
                    tests.extend([("full_chain", "full"), ("full_chain", "counts_chain"), ("role", "counts")])
                if split == "strict" and scope == "all":
                    tests.extend(
                        [("full", ctrl) for ctrl in ["plain", "aim", "prior", "old", "step", "gun", "reverse", "wall"]]
                    )
                    tests.extend([("aim", "counts"), ("counts", "base"), ("base", "plain")])
                if task in p["timing"]:
                    tests.extend(
                        [
                            ("timing", "full"),
                            ("timing", "direct60"),
                            ("timing30", "full"),
                            ("timing", "timing_counts"),
                            ("timing", "timing_wrong"),
                        ]
                    )
                    if task in KEYS:
                        tests.append(("timing", "full_chain"))
                for name, ref in tests:
                    q = p[name][task][use]
                    loss = (truth - q) ** 2
                    base = (truth - p[ref][task][use]) ** 2
                    rows.append(
                        dict(
                            age=age,
                            scope=scope,
                            task=task,
                            split=split,
                            model=name,
                            ref=ref,
                            n=len(q),
                            hits=truth.sum(),
                            pred=q.mean(),
                            rate=truth.mean(),
                            brier=loss.mean(),
                            base=base.mean(),
                            **ci(base - loss),
                        )
                    )


def tactical(t, forms, y, d, p):
    # A three-stage binary decomposition. Avoid prediction clipping
    # between forks except in the constituent binary regressions.
    r = t["r"]
    g, cv = folds(d, r)
    attack = y["fight"]
    wait = y["wait"]
    outcomes = ["late", "opened", "fall", "survive", "trade", "death", "victim", "win"]
    labels = np.column_stack([y[key] for key in outcomes]).astype(float)
    reg = ridge(forms["full"], labels, r >= 0, g, cv, 60, True)
    for s, h in p.items():
        h["direct60"] = dict(zip(outcomes, reg[s].clip(0, 1).T, strict=True))
    for method, k, penalty in [
        ("timing", "full", 60),
        ("timing30", "full", 30),
        ("timing_counts", "counts", 60),
        ("timing_wrong", "wrong", 60),
    ]:
        x = forms[k]
        fired = ridge(x, labels, attack, g, cv, penalty, True)
        silent = ridge(x, labels[:, 5:], wait & ~attack, g, cv, penalty, True)
        early = ridge(x, labels[:, 5:], ~wait, g, cv, penalty, True)
        # All three branches evaluated at every decision without
        # observing whether the helper goes on to act.
        for s, h in p.items():
            z = h[k]["wait"]
            a = h[k + "_chain"]["fight"]
            assert np.all(a <= z)
            pay = fired[s].clip(0, 1) * a[:, None]
            pay[:, 5:] += silent[s].clip(0, 1) * (z - a)[:, None] + early[s].clip(0, 1) * (1 - z)[:, None]
            assert (pay >= -1e-12).all() and (pay <= 1 + 1e-12).all()
            pay = pay.clip(0, 1)
            h[method] = dict(zip(outcomes, pay.T, strict=True))


def alerts(d, t, y, p, rows):
    age = t["age"]
    r = t["r"]
    tick = t["tick"]
    total = len(np.unique(r))
    for model in ["full", "full_chain", "timing", "counts_chain"]:
        for task, cut in [
            ("late", 0.2),
            ("late", 0.25),
            ("late", 0.30),
            ("fight", 0.3),
            ("fight", 0.4),
            ("fight", 0.45),
            ("fall", 0.12),
        ]:
            if task not in p[model]:
                continue
            q = p[model][task]
            idx = first(r, tick, q, q >= cut)
            if not len(idx):
                continue
            good = idx[y[task][idx]]
            lag = np.minimum(t["lag"], t["hit"]) if task == "fight" else t["lag"]
            assert (t["lead"][good] >= 64).all() and (lag[good] >= 64).all()
            rows.append(
                dict(
                    age=age,
                    scope="calls",
                    task=task,
                    model=model,
                    split="strict",
                    n=len(idx),
                    hits=len(good),
                    pred=q[idx].mean(),
                    rate=len(good) / len(idx),
                    miss=len(idx) - len(good),
                    cut=cut,
                    rounds=total,
                    coverage=len(idx) / total,
                    lead=np.median(lag[good]) / 64 if len(good) else None,
                    first_action=np.median(t["lead"][good]) / 64 if len(good) else None,
                    two=(t["lead"][good] >= 128).sum(),
                    opened=y["opened"][idx].sum(),
                    fall=y["fall"][idx].sum(),
                    trade=y["trade"][idx].sum(),
                    won=y["win"][idx].sum(),
                    rush=(~y["wait"][idx]).sum(),
                )
            )
            if age == 0 and ((model == "full_chain" and cut == 0.3) or (model == "timing" and cut == 0.25)):
                for yes in (True, False):
                    pick = idx[y["fight"][idx] == yes]
                    control = p["counts_chain"][task] if task == "fight" else p["timing_counts"][task]
                    gain = q - control
                    rank = gain + 0.15 * y["trade"] + 0.05 * (t["lead"] >= 128) + 0.05 * t["current"][:, 0]
                    for i in pick[np.argsort(-rank[pick])[:4]]:
                        a = d.iloc[r[i]]
                        print(
                            "example",
                            task,
                            yes,
                            a.demo,
                            a["round"],
                            int(tick[i]),
                            slot(t["v"][i]),
                            slot(t["j"][i]),
                            int(t["hp"][i]),
                            t["current"][i],
                            t["cue"][i].round(1),
                            round(t["turn"][i], 1),
                            round(t["opening"][i], 2),
                            round(q[i], 3),
                            round(control[i], 3),
                            {k: int(t[k][i]) for k in ["lead", "lag", "hit", "death", "fire"]},
                            {k: int(y[k][i]) for k in ["victim", "trade", "win"]},
                            flush=True,
                        )
    for task in ["late", "fight", "fall"]:
        for model in ["full", "full_chain", "timing"]:
            if task not in p[model]:
                continue
            q = p[model][task]
            for lo, hi in zip(
                [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4], [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 1.01], strict=True
            ):
                mask = (q >= lo) & (q < hi)
                if not mask.any():
                    continue
                rows.append(
                    dict(
                        age=age,
                        scope="calibration",
                        task=task,
                        model=model,
                        split="strict",
                        n=mask.sum(),
                        hits=y[task][mask].sum(),
                        pred=q[mask].mean(),
                        rate=y[task][mask].mean(),
                        cut=lo,
                    )
                )


def main():
    dataset = load()
    d, z, b, raw, fall = dataset
    rows = []
    for age in [0, 32]:
        t, q, y = boundaries(*dataset, age)
        design = features(d, t, q, b, raw)
        print("ready", age, flush=True)
        forecast = fit(d, t, y, design)
        tactical(t, design, y, d, forecast)
        evaluate(d, t, y, forecast, rows)
        alerts(d, t, y, forecast["strict"], rows)
        print(pd.DataFrame(rows).query("age==@age and scope=='calls' and model=='full_chain'").to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT / "hemimorphiteview.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
