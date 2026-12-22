"""Hiddenite. Which teammate initiates a fight when only one has a gun out?

Development spectator data only, quiet preplant Monazite pauses. Require at least two
living players on each team and no gunshot or opposing HP on ticks -63..0.
Pick one friendly pair per eligible side within 600 units and a potential
common foe within 1100 of at least one of them. Rank triples by prefix
distance and sight geometry only. Front is the closer friend to this foe.
Either friend may actually engage any opponent. Repeated clocks can share
players, as can both teams' forecasts of the same fight.

Primary fixed before scoring. Forecast who deals or takes the first
opposing gun damage involving either teammate by +192. Five states are
Front deals, Front takes, Rear deals, Rear takes, None. Require >=32 ticks
before the next gunshot or opposing damage anywhere. Score earlier, absent,
tied and short-round misses as None. No conditioning on subsequent contact
or survival in the primary. Compare strict summed Brier of Role to Bag.
Hold P(contact with lead) fixed. Role assigns each player's current gun
readiness, Bag knows the count, current equipment value and aggregate
held items but not which player is carrying which. Both have movement
history, aim, sight and estimated cues. Readiness requires an active
gun with ammunition, no reload flag and no current estimated flash.
This says nothing about the end of a deploy or actual reaction time.

Raw drops the lead constraint. Long needs 64 ticks. Fire and Long_fire
forecast which teammate first discharges a firearm, irrespective of aim,
by +192 with 32 and 64 ticks lead. First requires positive HP. Ready vs
Bag adds role readiness main effects, Role adds interactions with
movement, aim and exposure. Lag uses -32 held gear with present flash.
Average replaces each weapon flag by half the pair's current count.
Wrong swaps current readiness with probability 1/2 per opportunity,
refitting with the same corruptions. Random swaps are fixed before fits.
Swap reverses role assignments at inference only. Item uses each actor's
current and prior held status and movement interactions. Shared adds
common steps and alignment after them to Item. Each controlled refit
changes only that role model, keeping the shared event mass identical.

Masked steps from Prehnite require distance <=1100, ignore the
listener's own footsteps, and suppress eight-tick bins containing
another friendly step nearby. Shared requires the same opponent and
same bin in -47..-16. Turns compare -16 and now to a frozen bearing.
Shift uses reports 32 ticks earlier, Other cycles emitters among living
opponents, Floor uses recent movement in place of reports. Geometry
probes freeze facing, cover and smoke and project observed motion.
These observations cannot identify actual perception, intent or comms.

All event rates use only training labels. Ridge with unpenalized
intercept, clipping and normalization. Event mass averages training
estimates of P(quiet) P(contact | quiet) and the reverse factorization.
Role probabilities conditional on the event are learned on training
contacts alone and applied at every read. Met is an additional check
restricted to actual events. Strict excludes teams, event and map,
Teams allows shared maps, Maps excludes map only. All panels overlap.
Paired 95% bootstrap intervals resample series with forecasts fixed.
Positive forecast gains reduce Brier. Secondary contrasts are
exploratory with no multiple comparison correction. Ridge penalties
are 36 for timing and 65 otherwise. Bare removes individual step
predictors from Item's role fit only. All timing models use Bag.

Support after an incoming first wound requires the *other* teammate
to inflict gun HP on the attacker strictly later within 128 ticks.
Rescue adds wounded player's survival, Trade requires the attacker kill
the wounded ally then be shot dead by their partner, both by tick +320.
Adverse requires the first opponent killing the hit player and no
Trade. Initiative requires the first hitter dealing HP and surviving.
Double requires both partners damaging the same opponent by +192.
Same means a first exchange with the nominated foe. Lead to initial
contact is 32 ticks except for Same_long, Lead_long and Hurt_long.
These require 64 ticks, with Lead_long requiring outgoing first damage
and Hurt_long the reverse. Failure is both dead by +320 plus contact.
Win is unconditional on action. Price four hypothetical roles in
training and integrate with held mass. Direct omits all roles.
No-event opportunities remain in prospectively scored rates.
One restricts to pairs with one ready gun, Odd also to actual events,
Cross also to one advancing toward the predicted foe faster than
75 units/s, Common to any shared emitter, Hidden to no opposing wall
line at the pause. Selected and Original count correct top choices on
positive observations. None is included in the Brier but not ranked.
Conditional rows further restrict to a 32-tick lead and a first pair
shot. Weapon means fired by the originally ready member, Switch by
the other. HP counts that same player dealing the first wound.
In role rows compare which partner acted when only one gun was ready.
Front and Rear restrict which of them is ready. Open, Receive, Shoot
and Finish omit the lead requirement. Half and Late require dealing
first damage with 32 and 64 tick leads. Matched comparisons hold the
Front role fixed and compare Front readiness versus Rear readiness.
Use overlap-weighted means within exact cells for team side, pair
spacing, aim on both players, speed and potential opening. Motion adds
advance and potential view. Tight includes utility and common steps.
Alert rows use one prediction at the first crossing in each round.
Only requires one ready partner. Suffix 100 is retrospective volume.
For Same_clock, pick the best pair on the first pause passing a fixed
mass threshold for 100 or 300 rounds, then compare role choices. Mixed
also requires exactly one ready partner. Alerts report observed vs
predicted accuracy, lead in seconds to global action, delay to pair
shot or first pair wound among successes. Early counts action too soon.
Examples use 1-based slots at 64 ticks/s, 999 absent and 193 for no hit.
"""

import numpy as np
import pandas as pd
from bastnasiteview16 import wrap
from dioptasecue16 import strata
from garnetcue16 import stats
from history16 import OUT
from monazitecue16 import load
from onyxcue16 import alerts
from peonycue16 import slot
from prehnitecue16 import packets


def pick(u, f):
    # Candidate assignment deliberately ignores movement, cues and held
    # status. Both partners must be alive at the pause.
    p, b = np.triu_indices(5, 1)
    P = np.array([np.r_[p, p + 5], np.r_[b, b + 5]]).T
    h = u["snap"][::2]
    x = h[:, :, :3]
    live = h[:, :, 5] > 0
    ally_distance = np.linalg.norm(x[:, P[:, 0]] - x[:, P[:, 1]], axis=2)
    a, ix = np.where((ally_distance <= 600) & live[:, P].all(2))
    friends = P[ix]
    foes = 5 * (1 - friends[:, 0:1] // 5) + np.arange(5)
    edge = friends[:, :, None] * 5 + foes[:, None, :] % 5
    rows = a[:, None, None]
    near = f["state"][rows, edge, 0]
    ray = f["state"][rows, edge, 13]
    risk = (near + 0.3 * ray).max(1) + 0.6 * near.min(1)
    risk[near.max(1) < np.exp(-1100 / 900)] = -1
    place = 2 * a + friends[:, 0] // 5
    order = np.lexsort((ix, -risk.max(1), place))
    w = order[np.unique(place[order], return_index=True)[1]]
    w = w[risk[w].max(1) > 0]
    focus_col = risk[w].argmax(1)
    threat = foes[w, focus_col]
    cl = near[w, :, focus_col]
    # Keep slot order for distance ties.
    partners = np.where((cl[:, 0] < cl[:, 1])[:, None], friends[w, ::-1], friends[w])
    assert np.unique(place[w]).size == len(w)
    return a[w], partners, foes[w], threat, ally_distance[a[w], ix[w]]


def events(u, z):
    # From complete event archives, collect later partner return damage
    # even when it follows an earlier exchange between those two slots.
    q, row, p, e, lead = [z[x] for x in ("q", "row", "p", "e", "lead")]
    w = row[:, None, None]
    out = u["damage"][w, p[:, :, None] * 5 + e[:, None, :] % 5]
    taken = u["damage"][w, e[:, None, :] * 5 + p[:, :, None] % 5]
    full = np.stack([out, taken], axis=2).reshape(len(q), 20)
    lag = full.min(1)
    idx = full.argmin(1)
    first = (lag <= 192) & ((full == lag[:, None]).sum(1) == 1)
    role = idx // 5
    actor = role // 2
    hurt = (role % 2) == 1
    target = e[q, idx % 5]
    partner = p[q, 1 - actor]
    victim = p[q, actor]
    death = u["death"][row[:, None], p]
    shot = u["shot"][row[:, None], p]
    fire = (shot.min(1) <= 192) & (shot[:, 0] != shot[:, 1])
    shooter = shot.argmin(1)
    assert (lead[first] <= lag[first]).all()
    assert (lead[fire] <= shot[fire].min(1)).all()
    kill = u["kill"][row, target, victim]
    reply = u["kill"][row, partner, target]
    counter = np.full(len(q), 999)
    sub = np.flatnonzero(first & hurt)
    ev = np.load(OUT / "popfire-local.npz")["events"]
    _, _, i, j, gun, kind, hp = ev.T
    ev = ev[(gun == 1) & (kind == 0) & (hp > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)]
    r = z["r"][sub]
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    rep = np.repeat(np.arange(len(sub)), hi - lo)
    pos = np.arange(len(rep)) + (hi - (hi - lo).cumsum())[rep]
    pick = sub[rep]
    dt = ev[pos, 1] - z["tick"][pick]
    use = (dt > lag[pick]) & (dt <= lag[pick] + 128) & (ev[pos, 2] == partner[pick]) & (ev[pos, 3] == target[pick])
    np.minimum.at(counter, pick[use], dt[use])
    hit = counter <= 320
    assert not (hit & (~first | ~hurt)).any()
    returned = first & hurt & (kill < reply) & (reply <= 320)
    covered = hit & (death[q, actor] > 320)
    two = (out[q, 1 - actor, idx % 5] <= 192) & (out[q, actor, idx % 5] <= 192)
    common = target == z["focus"]
    z.update(
        lag=lag,
        first=first,
        role=role,
        actor=actor,
        hurt=hurt,
        target=target,
        kill=kill,
        reply=reply,
        death=death,
        shot=shot,
        fire=fire,
        shooter=shooter,
        counter=counter,
        match=common,
    )
    z["auxiliary"] = dict(
        support=hit,
        rescue=covered,
        trade=returned,
        adverse=first & hurt & (kill <= 320) & ~returned,
        initiative=first & ~hurt & (death[q, actor] > 320),
        double=first & two,
        same=first & common,
        failure=first & (death <= 320).all(1),
    )
    print(
        "events", len(q), first.sum(), (first & (lead >= 32)).sum(), fire.sum(), hit.sum(), returned.sum(), flush=True
    )


def cohort():
    u, f = load()
    a, p, e, target, distance = pick(u, f)
    row = 2 * a + p[:, 0] // 5
    q = np.arange(len(a))
    assert u["live"][row[:, None], p].all() and u["live"][row, target].all()
    ids = u["absolute"][::2]
    pos = np.load(OUT / "finepose-local.npy", mmap_mode="r")[ids]
    for t in range(1, 17):
        gap = u["live"][::2] & (pos[:, t, :, 5] <= 0)
        pos[:, t][gap] = pos[:, t - 1][gap]
    reports = packets(u, pos)
    info = reports[a[:, None, None], e[:, None, :], p[:, :, None]]
    active = u["live"][row[:, None], e]
    info &= active[:, None, :, None]
    gear = np.load(OUT / "readystate-local.npy", mmap_mode="r")[ids[a, None], :, p]
    assert gear.shape == (len(q), 2, 5, 3)
    z = dict(
        a=a,
        q=q,
        p=p,
        e=e,
        live=active,
        row=row,
        focus=target,
        near=distance,
        steps=info,
        gear=gear,
        group=u["group"][row],
        folds=u["folds"],
        frame=u["frame"].iloc[row].reset_index(drop=True),
        r=u["r"][row],
        tick=u["tick"][row],
        lead=u["lead"][row],
        win=u["win"][row],
    )
    events(u, z)
    return z, u, f, pos


def design(z, u, f, pos):
    q, a, p, e, foe, live = [z[k] for k in ("q", "a", "p", "e", "focus", "live")]
    b = a[:, None, None]
    col = foe % 5
    own = p[:, :, None]
    enemy = e[:, None, :]
    edge = own * 5 + enemy % 5
    pair = np.minimum(own, enemy) * 5 + np.maximum(own, enemy) - 5
    s = f["state"][b, edge]
    view = f["cue"][b, edge]
    path = f["x"][b, pair]
    probe = f["side"][b, edge]
    move = f["forward"][b, edge]
    focus = s[q, :, col]
    x = u["snap"][z["row"]]
    t = x[q[:, None], p]
    team = u["live"][z["row"]]
    ours = p[:, 0:1] // 5 == np.arange(10) // 5

    def fields(*cols):
        return np.stack(np.broadcast_arrays(*cols), axis=2).astype("f")

    def flat(*cols):
        return np.column_stack([np.asarray(v).reshape(len(q), -1) for v in cols]).astype("f")

    def resource(same):
        ok = team & same
        return flat(
            ok.sum(1), (x[:, :, 5] * ok).sum(1) / 100, (x[:, :, 6] * ok).sum(1) / 100, (x[:, :, 7] * ok).sum(1) / 5000
        )

    def best(v):
        return np.where(live[:, None, :], v, 0).max(2)

    # Avoid joint aim scores that are themselves gated by readiness.
    global_info = f["state"][:, :25]
    danger = global_info[:, :, 0] * np.maximum(global_info[:, :, 2], global_info[:, :, 3])
    room = flat(
        np.ones(len(q)),
        p[:, 0] < 5,
        z["frame"].seconds.to_numpy() / 100,
        resource(ours),
        resource(~ours),
        z["near"] / 600,
        danger[a].max(1),
        global_info[a, :, 9:11].max((1, 2)),
        f["x"][a, :, 2].max(1),
    )
    r = a[:, None]
    current = pos[r, -1, p, :2]
    past = pos[r, -3, p, :2]
    v = (current - past) / 62.5
    speed = np.linalg.norm(v, axis=2)
    approach = pos[r, -1, foe[:, None], :2] - current
    advance = (v * approach).sum(2) / np.linalg.norm(approach, axis=2).clip(min=1)
    old = pos[r, -5, p, :2]
    earlier = np.linalg.norm(past - old, axis=2) / 62.5
    turning = np.abs(wrap(pos[r, -1, p, 3] - pos[r, -3, p, 3])) / 90
    similar = np.cos(np.deg2rad(t[:, 0, 3] - t[:, 1, 3]))
    xy = pos[b, -3, enemy, :2] - pos[b, -3, own, :2]
    bearing = np.degrees(np.arctan2(xy[:, :, :, 1], xy[:, :, :, 0]))
    before = np.abs(wrap(bearing - pos[b, -3, own, 3]))
    after = np.abs(wrap(bearing - pos[b, -1, own, 3]))
    turn = (before - after).clip(-35, 35) / 35
    align = np.exp(-after / 20)
    physical = fields(
        speed,
        earlier,
        speed - earlier,
        advance,
        turning,
        best(align),
        best(align * turn),
        turn[q, :, col],
        align[q, :, col],
        *[focus[:, :, j] for j in (0, 2, 3, 9, 10, 13, 15, 17, 19)],
        *[best(s[:, :, :, j]) for j in (0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25)],
        *[best(view[:, :, :, j]) for j in (4, 5)],
        *[best(probe[:, :, :, j]) for j in (0, 1, 2, 3)],
        *[best(path[:, :, :, j]) for j in (1, 2, 3, 7)],
        *[best(move[:, :, :, j]) for j in (0, 1, 5, 6)],
    )
    reach = best(path[:, :, :, 2])
    own_ray = best(path[:, :, :, 2] * s[:, :, :, 2])
    opposition = best(path[:, :, :, 2] * s[:, :, :, 3])
    door = fields(
        reach,
        own_ray,
        opposition,
        np.log1p(25 * own_ray),
        np.log1p(25 * opposition),
        best(s[:, :, :, 2] * probe[:, :, :, 2]),
        best(s[:, :, :, 3] * probe[:, :, :, 3]),
        best(s[:, :, :, 2] * move[:, :, :, 1]),
        best(s[:, :, :, 3] * move[:, :, :, 1]),
    )
    geom = flat(room, similar, (v[:, 0] * v[:, 1]).sum(1), physical, door)
    kind, ammo, reload = z["gear"].transpose(3, 0, 1, 2)
    flash = focus[:, :, 24] > 0
    held = (kind >= 4) & (ammo > 0) & (reload == 0)
    ready = held & ~flash[:, :, None]
    active = ready[:, :, -1]
    np.testing.assert_array_equal(active, focus[:, :, 16] > 0)
    utility = kind[:, :, -1] == 2
    item = fields(
        active,
        utility,
        kind[:, :, -1] == 1,
        kind[:, :, -1] == 4,
        kind[:, :, -1] == 3,
        reload[:, :, -1] == 1,
        ammo[:, :, -1].clip(0, 30) / 30,
        ready[:, :, -2],
        ready[:, :, -3],
        active & ~ready[:, :, -2],
        active & (kind[:, :, -2] == 2),
        (kind == 2).any(2),
        (reload == 1).any(2),
    )
    pooled = item.sum(1)
    heat = best(s[:, :, :, 2])
    threat = best(s[:, :, :, 3])
    oriented = fields(
        speed,
        advance,
        focus[:, :, 0],
        focus[:, :, 2],
        focus[:, :, 3],
        heat,
        best(s[:, :, :, 9]),
        best(s[:, :, :, 10]),
        reach,
        own_ray,
        opposition,
    )
    main = z["steps"][:, :, :, 4:8]
    signal = main.any(3)
    cues = fields(
        best(signal),
        best(signal * align),
        best(signal * turn),
        signal[q, :, col],
        best(z["steps"][:, :, :, 8:].any(3)),
        best(z["steps"][:, :, :, :4].any(3)),
    )
    bare = flat(geom, pooled)
    bag = flat(bare, cues)
    rng = np.random.default_rng(102)
    reverse = rng.integers(0, 2, len(q)).astype(bool)
    scramble = np.where(reverse[:, None], active[:, ::-1], active)

    def role(when):
        return flat(when, when[:, :, None] * oriented)

    person = flat(
        item, role(active), utility[:, :, None] * oriented, fields(active * heat * speed, active * threat * advance)
    )

    def shared(packet):
        common = (packet[:, 0] & packet[:, 1]).any(2)
        same = common[:, None, :]
        either = (active[:, :, None] * align).max(1)
        watch = active[:, :, None] * align
        return flat(
            common.any(1),
            common[q, col],
            common.sum(1),
            best(same * turn),
            best(same * align),
            best(same * watch),
            best(same * watch * turn),
            best(same * watch * advance[:, :, None]),
            (common * either).max(1),
            (common * watch.min(1)).max(1),
            (common * watch.max(1) * turn.max(1)).max(1),
        )

    ix = np.arange(5)
    eligible = (ix[:, None] != ix[None, :]) & live[:, None, :]
    rotated = np.where(eligible, (ix[None, :] - ix[:, None]) % 5, 10).argmin(2)
    rotated = np.where(live, rotated, ix)
    assert np.all(np.sort(rotated, axis=1) == ix)
    other = main[q[:, None, None], np.arange(2)[None, :, None], rotated[:, None, :]]
    prior = z["steps"][:, :, :, :4]
    floor = []
    for when in range(-6, -2):
        dx = pos[b, when, enemy, :3] - pos[b, when, own, :3]
        stride = pos[b, when, enemy, :2] - pos[b, when - 1, enemy, :2]
        floor.append((np.linalg.norm(dx, axis=3) <= 1100) & (np.linalg.norm(stride, axis=3) >= 18) & live[:, None, :])
    pseudo = np.stack(floor, axis=3)
    average = np.broadcast_to(active.mean(1)[:, None], active.shape)
    forms = dict(
        bag=bag,
        ready=flat(bag, active),
        role=flat(bag, role(active)),
        average=flat(bag, role(average)),
        lag=flat(bag, role(ready[:, :, -2])),
        wrong=flat(bag, role(scramble)),
        item=flat(bag, person),
        bare=flat(bare, person),
        shared=flat(bag, person, shared(main)),
        shift=flat(bag, person, shared(prior)),
        other=flat(bag, person, shared(other)),
        floor=flat(bag, person, shared(pseudo)),
    )
    common = (main[:, 0] & main[:, 1]).any(2)
    z.update(
        ready=active,
        utility=utility,
        kind=kind[:, :, -1],
        prior=ready[:, :, -2],
        step=common.any(1),
        common=common[q, col],
        crossing=(advance > 0.3).any(1),
        speed=speed,
        advance=advance,
        view=focus[:, :, 9] > 0,
        open=reach > 0,
        aim=heat,
        foeaim=threat,
        unseen=(s[:, :, :, 13:15].max((1, 2, 3)) == 0),
        aligned=align[q, :, col] > 0.3,
        marked=signal[q, :, col],
        neutral=flat(bag, role(active[:, ::-1])),
    )
    print("support", len(q), (active.sum(1) == 1).sum(), common.any(1).sum(), z["crossing"].sum(), flush=True)
    return forms


def fit(z, x, y, m, split, extra=None, lam=65):
    # Split-specific linear statistics, including the intercept. Swap
    # uses only transformed *test* rows with the original Role fit.
    x = np.ascontiguousarray(x, dtype=float)
    y = np.ascontiguousarray(y, dtype=float)
    grouped = z["group"]
    take = np.flatnonzero(m)
    ordered = take[np.argsort(grouped[take], kind="stable")]
    count = grouped.max() + 1
    blocks = np.split(ordered, np.searchsorted(grouped[ordered], np.arange(1, count)))
    xx = np.stack([x[k].T @ x[k] for k in blocks])
    xy = np.stack([x[k].T @ y[k] for k in blocks])
    penalty = lam * np.eye(x.shape[1])
    penalty[0, 0] = 0
    out = {}
    for name, folds in split.items():
        p = np.empty_like(y)
        alt = np.empty_like(y)
        for train, test in folds:
            w = np.linalg.solve(xx[train].sum(0) + penalty, xy[train].sum(0))
            idx = test[grouped]
            p[idx] = x[idx] @ w
            if extra is not None:
                alt[idx] = extra[idx] @ w
        out[name] = p, alt
    return out


def forecast(z, forms):
    n = len(z["q"])
    full = np.ones(n, bool)
    half = z["lead"] >= 32
    long = z["lead"] >= 64
    raw = z["first"]
    shot = z["fire"]
    names = ["first", "raw", "long", "fire", "long_fire"]
    is_quiet = [half, full, long, half, long]
    contact = [raw] * 3 + [shot] * 2
    active = {k: a & b for k, a, b in zip(names, is_quiet, contact, strict=True)}
    truth = {}
    for name, m in active.items():
        role = z["shooter"] if name in ("fire", "long_fire") else z["role"]
        size = 2 if name in ("fire", "long_fire") else 4
        truth[name] = np.eye(size)[role] * m[:, None]
    aux = list(z["auxiliary"])
    for name in aux:
        truth[name] = z["auxiliary"][name] & half
    truth["win"] = z["win"]
    truth["same_long"] = active["long"] & z["match"]
    truth["lead_long"] = truth["same_long"] & ~z["hurt"]
    truth["hurt_long"] = truth["same_long"] & z["hurt"]
    # Every arm uses the same initial estimate of contact at the given
    # lead. Both conditional directions are integrated, no held filtering.
    x = forms["bag"]
    folds = z["folds"]

    def stage(targets, mask):
        y = np.column_stack(targets)
        model = fit(z, x, y, mask, folds, lam=36)
        return {k: p.clip(0.0001, 0.9999) for k, (p, _) in model.items()}

    base = stage([half, long, raw, shot], full)
    conditional = {lag: stage([raw, shot], m) for lag, m in [(32, half), (64, long)]}
    reverse = {j: stage([half, long], m) for j, m in enumerate([raw, shot])}
    mass = {split: {} for split in folds}
    for split in folds:
        p = base[split]
        for name, lag, j in [("first", 32, 0), ("long", 64, 0), ("fire", 32, 1), ("long_fire", 64, 1)]:
            t = int(lag == 64)
            mass[split][name] = (p[:, t] * conditional[lag][split][:, j] + p[:, j + 2] * reverse[j][split][:, t]) / 2
        mass[split]["raw"] = p[:, 2]
    bank = {split: {} for split in folds}
    keep = ("bag", "ready", "role", "item", "shared", "lag", "wrong", "average")
    for method, x in forms.items():
        panels = folds if method in keep else {"strict": folds["strict"]}
        extra = z["neutral"] if method == "role" else None
        for name, m in active.items():
            y = truth[name]
            if name == "first":
                y = np.column_stack([y] + [truth[t] for t in aux])
            if name == "long":
                y = np.column_stack([y, z["match"], z["match"] & ~z["hurt"], z["match"] & z["hurt"]])
            model = fit(z, x, y, m, panels, extra)
            for split, (pred, swap) in model.items():
                for arm, val in [(method, pred), ("swap", swap)]:
                    if arm == "swap" and extra is None:
                        continue
                    d = bank[split].setdefault(arm, {})
                    k = truth[name].shape[1]
                    p = val[:, :k].clip(0.005, 0.995)
                    p = p / p.sum(1, keepdims=True)
                    d[name] = p * mass[split][name][:, None]
                    if name == "first":
                        for j, key in enumerate(aux):
                            d[key] = val[:, k + j].clip(0.001, 0.999) * mass[split][name]
                    if name == "long":
                        for j, key in enumerate(("same_long", "lead_long", "hurt_long")):
                            d[key] = val[:, k + j].clip(0.001, 0.999) * mass[split][name]
    # Additional team pricing uses the SAME price model for every
    # conditional posterior. Compare the price path to raw direct Bag.
    role = truth["first"]
    direct = fit(z, forms["bag"], truth["win"][:, None], full, folds)
    price = np.c_[forms["bag"], role]
    y = truth["win"][:, None].astype(float)
    # Compute branch prices only from each training block. At inference,
    # supply hypothetical contact roles, never the actual label.
    demo = z["group"]
    price = price.astype(float)
    reg = np.eye(price.shape[1]) * 65
    reg[0, 0] = 0
    blocks = [price[demo == j] for j in range(1 + demo.max())]
    xx = np.stack([v.T @ v for v in blocks])
    xy = np.stack([v.T @ y[demo == j] for j, v in enumerate(blocks)])
    for split, d in bank.items():
        intercept = np.empty(n)
        diff = np.empty((n, 4))
        for tr, te in folds[split]:
            w = np.linalg.solve(xx[tr].sum(0) + reg, xy[tr].sum(0))[:, 0]
            intercept[te[demo]] = forms["bag"][te[demo]] @ w[:-4]
            diff[te[demo]] = w[-4:]
        for h in d.values():
            h["win"] = ((h["first"] * diff).sum(1) + intercept).clip(0, 1)
        d["direct"] = {"win": direct[split][0][:, 0].clip(0, 1)}
    return truth, bank


def evaluate(z, truth, bank):
    rows = []
    one = z["ready"].sum(1) == 1
    comparisons = [
        ("role", "bag"),
        ("role", "lag"),
        ("role", "wrong"),
        ("role", "swap"),
        ("ready", "bag"),
        ("role", "ready"),
        ("item", "role"),
        ("shared", "item"),
        ("shared", "bag"),
        ("item", "bare"),
        ("shared", "other"),
        ("shared", "shift"),
        ("shared", "floor"),
        ("role", "average"),
    ]
    for split, d in bank.items():
        for test, obs in truth.items():
            multi = obs.ndim == 2
            sets = dict(all=z["q"] >= 0, one=one, cross=one & z["crossing"], common=z["step"], hidden=z["unseen"])
            if multi:
                sets.update(met=obs.any(1), odd=one & obs.any(1))
            for group, m in sets.items():
                if not m.any() or (
                    group not in ("all", "one") and (split != "strict" or test not in ("first", "raw", "fire", "long"))
                ):
                    continue
                y = obs[m]
                pred = {}
                errors = {}
                condition = group in ("met", "odd")
                for k, store in d.items():
                    if test not in store:
                        continue
                    p = store[test][m]
                    if condition:
                        p = p / p.sum(1, keepdims=True)
                    pred[k] = p
                    diff = p - y
                    errors[k] = np.sum(diff**2, axis=1) + diff.sum(1) ** 2 if multi else diff**2
                for model, ref in comparisons + ([("role", "direct"), ("bag", "direct")] if test == "win" else []):
                    if model not in pred or ref not in pred:
                        continue
                    if group not in ("all", "one") and (model, ref) not in [comparisons[j] for j in (0, 1, 3, 7)]:
                        continue
                    if (not multi or split != "strict") and (model, ref) not in (
                        comparisons[:4]
                        + comparisons[6:9]
                        + [("role", "direct"), ("bag", "direct"), ("role", "average")]
                    ):
                        continue
                    if not multi and group != "all" and test not in ("same", "same_long", "lead_long", "hurt_long"):
                        continue
                    gap = errors[ref] - errors[model]
                    row = dict(
                        split=split,
                        test=test,
                        subset=group,
                        model=model,
                        ref=ref,
                        n=m.sum(),
                        events=y.sum(),
                        rate=y.sum() / len(y),
                        expected=pred[model].sum() / len(y),
                        err=errors[model].mean(),
                        prev=errors[ref].mean(),
                        gain=gap.mean(),
                        **stats(z["frame"][m], gap),
                    )
                    if multi:
                        k = np.arange(len(y))
                        row["selected"] = y[k, pred[model].argmax(1)].sum()
                        row["original"] = y[k, pred[ref].argmax(1)].sum()
                    rows.append(row)
    return rows


def contrast(z, truth):
    # Make both sides of a single armed pair compete for initiative.
    rows = []
    ready = z["ready"]
    one = ready.sum(1) == 1
    first = z["first"]
    actor = z["actor"]
    leading = ready[:, 0]
    keeper = ready.argmax(1)
    utility = z["utility"].any(1)
    quiet = z["lead"] >= 32
    tests = dict(
        open=first & ~z["hurt"],
        receive=first & z["hurt"],
        first=first,
        half=first & ~z["hurt"] & quiet,
        late=first & ~z["hurt"] & (z["lead"] >= 64),
        fire=z["fire"] & quiet,
        shoot=z["fire"],
        finish=z["auxiliary"]["initiative"],
        exposed=z["auxiliary"]["adverse"],
    )
    for label, mask in dict(
        all=one,
        front=one & leading,
        rear=one & ~leading,
        step=one & z["step"],
        run=one & z["crossing"],
        utility=one & utility,
        met=one & truth["first"].any(1),
        gun=one & truth["fire"].any(1),
    ).items():
        for test, event in tests.items():
            unit = z["shooter"] if test in ("fire", "shoot") else actor
            v = event & (unit == keeper)
            w = event & ~v
            gap = v[mask].astype(float) - w[mask]
            rows.append(
                dict(
                    split="role",
                    test=test,
                    subset=label,
                    model="armed",
                    ref="other",
                    n=mask.sum(),
                    events=event[mask].sum(),
                    rate=v[mask].mean(),
                    expected=w[mask].mean(),
                    gain=gap.mean(),
                    **stats(z["frame"][mask], gap),
                )
            )
    # At one-weapon clocks, a first discharge could be suppressive,
    # unrelated or directly effective. Count actual HP separately.
    first_fire = z["fire"] & quiet
    own = z["shooter"] == keeper
    for label, mask in [("all", one), ("common", one & z["step"]), ("advance", one & z["crossing"])]:
        for tag, ind in [("weapon", first_fire & own), ("switch", first_fire & ~own)]:
            pick = ind & mask
            for test, event in dict(
                hp=first & ~z["hurt"] & (actor == z["shooter"]),
                loses=first & z["hurt"] & (actor == z["shooter"]),
                ally_hp=first & ~z["hurt"] & (actor != z["shooter"]),
                intact=(z["death"] > 320).all(1),
                won=z["win"],
            ).items():
                if pick.any():
                    rows.append(
                        dict(
                            split="conditional",
                            test=test,
                            subset=label,
                            model=tag,
                            n=pick.sum(),
                            events=event[pick].sum(),
                            rate=event[pick].mean(),
                        )
                    )
    # Matched differences between the very same front role when that
    # player is ready vs the Rear alone being ready.
    front = actor == 0
    advance = z["advance"]
    present = z["view"]
    speed = z["speed"]
    equal = np.c_[
        z["p"][:, 0] < 5, z["near"] < 300, z["aim"][:, 0] > 0.3, z["aim"][:, 1] > 0.3, speed > 0.5, z["open"].any(1)
    ]
    cases = dict(
        simple=equal,
        motion=np.c_[equal, advance[:, 0] > 0.3, advance[:, 1] > 0.3, present.any(1)],
        tight=np.c_[equal, advance[:, 0] > 0.3, advance[:, 1] > 0.3, present.any(1), utility, z["step"]],
    )
    outcome = {k: ((z["shooter"] == 0 if k in ("fire", "shoot") else front) & v) for k, v in tests.items()}
    # Save team outcomes independent of which one landed first.
    outcome.update(
        safe=truth["initiative"],
        support=truth["support"],
        rescue=truth["rescue"],
        trade=truth["trade"],
        win=z["win"],
        alive=z["death"][:, 0] > 320,
        partner=z["death"][:, 1] > 320,
    )
    for label, cell in cases.items():
        sel = np.flatnonzero(one)
        for row in strata(z, sel, cell[sel], outcome, [("front", leading)]):
            row.update(subset=label, ref="rear")
            rows.append(row)
    return rows


def show(z, i, name, role, base, guess):
    frame = z["frame"].iloc[i]

    def pair(k):
        return z[k][i].tolist()

    print(
        name,
        frame.demo,
        frame["round"],
        frame.seconds,
        "idx",
        z["r"][i],
        z["tick"][i],
        [slot(v) for v in z["p"][i]],
        "foe",
        slot(z["focus"][i]),
        "ready",
        pair("ready"),
        "held",
        pair("kind"),
        "step",
        pair("marked"),
        "move",
        np.round(250 * z["advance"][i]).astype(int).tolist(),
        "guess",
        guess[i],
        "p",
        round(role[i], 4),
        round(base[i], 4),
        "lead",
        z["lead"][i],
        "shots",
        pair("shot"),
        "first",
        z["role"][i] if z["first"][i] else -1,
        "enemy",
        slot(z["target"][i]) if z["first"][i] else "-",
        "hp",
        z["lag"][i],
        "help",
        z["counter"][i],
        "dead",
        pair("death"),
        "won",
        z["win"][i],
        flush=True,
    )


def alerts_table(z, d, truth):
    rows = []
    q = z["q"]
    one = z["ready"].sum(1) == 1
    for method in ("bag", "role", "shared"):
        for test in ("first", "fire", "long", "long_fire", "same", "same_long", "support"):
            p = d[method][test]
            ref = d["bag"][test]
            y = truth[test]
            multi = p.ndim == 2
            shot = test in ("fire", "long_fire")
            when = 64 if test in ("long", "long_fire", "same_long") else 32
            if multi:
                guess = p.argmax(1)
                prob = p[q, guess]
                base = ref[q, guess]
                mark = y[q, guess].astype(bool)
                alternative = y[q, ref.argmax(1)].astype(bool)
                some = y.any(1)
            else:
                guess = q * 0 - 1
                prob = p
                base = ref
                mark = y
                alternative = y
                some = truth["long" if when == 64 else "first"].any(1)
            for label, keep in [("alert", q >= 0), ("only", one)]:
                if label == "only" and test in ("same_long", "support"):
                    continue
                top = np.zeros(1 + z["r"].max())
                np.maximum.at(top, z["r"][keep], prob[keep])
                budget = np.partition(top, -100)[-100]
                for level in (0.1, 0.2, 0.3, 0.4, budget):
                    if level <= 0:
                        continue
                    ix = alerts(z, 0, keep & (prob >= level), prob)
                    if len(ix) < 10:
                        continue
                    good = ix[mark[ix]]
                    v = mark[ix].astype(float) - alternative[ix]
                    row = dict(
                        split="strict",
                        subset=label + ("100" if level == budget else ""),
                        test=test,
                        model=method,
                        ref="bag" if multi else "calibration",
                        n=len(ix),
                        events=len(good),
                        rate=mark[ix].mean(),
                        expected=prob[ix].mean(),
                        threshold=level,
                        original=alternative[ix].sum() if multi else None,
                        selected=some[ix].sum(),
                        early=(z["lead"][ix] < when).sum(),
                        named=z["match"][good].sum() if not shot else None,
                        gap=mark[ix].mean() - prob[ix].mean(),
                    )
                    if multi:
                        row.update(gain=v.mean(), **stats(z["frame"].iloc[ix], v))
                    if len(good):
                        row.update(
                            lead=np.median(z["lead"][good]) / 64,
                            delay=np.median(z["shot"][good].min(1) if shot else z["lag"][good]) / 64,
                        )
                    rows.append(row)
                    if (
                        method == "role"
                        and (test, label)
                        in [("first", "only"), ("fire", "only"), ("support", "alert"), ("same_long", "alert")]
                        and level == budget
                    ):
                        order = ix[np.argsort((base - prob)[ix])]
                        for tag, condition in [
                            ("hit", mark & z["common"]),
                            ("clean", mark & ~z["step"]),
                            ("miss", ~mark & some),
                        ]:
                            sub = order[condition[order]]
                            if len(sub):
                                show(z, sub[0], test + tag, prob, base, guess)
    # Same named duet clocks and the same predicted mass for any event.
    # This isolates whether readiness changes which partner is selected.
    for test in ("first", "long", "fire", "long_fire"):
        y = truth[test]
        mass = d["bag"][test].sum(1)
        for label, keep in [("same_clock", q >= 0), ("mixed_clock", one)]:
            top = np.zeros(1 + z["r"].max())
            np.maximum.at(top, z["r"][keep], mass[keep])
            for budget in (100, 300):
                threshold = np.partition(top, -budget)[-budget]
                ix = alerts(z, 0, keep & (mass >= threshold), mass)
                for model in ("role", "shared", "lag", "average"):
                    a = d[model][test].argmax(1)
                    b = d["bag"][test].argmax(1)
                    role = y[ix, a[ix]]
                    base = y[ix, b[ix]]
                    gap = role - base
                    rows.append(
                        dict(
                            test=test,
                            subset=label + str(budget),
                            model=model,
                            ref="bag",
                            split="strict",
                            n=len(ix),
                            events=y[ix].sum(),
                            rate=role.mean(),
                            expected=d[model][test][ix, a[ix]].mean(),
                            original=base.sum(),
                            selected=role.sum(),
                            changed=(a[ix] != b[ix]).sum(),
                            gain=gap.mean(),
                            **stats(z["frame"].iloc[ix], gap),
                        )
                    )
    return rows


def main():
    z, u, f, pos = cohort()
    forms = design(z, u, f, pos)
    del u, f, pos
    truth, bank = forecast(z, forms)
    rows = evaluate(z, truth, bank)
    rows.extend(contrast(z, truth))
    rows.extend(alerts_table(z, bank["strict"], truth))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "hiddenitecue.csv", index=False, float_format="%.10f")
    print(
        table.loc[
            (table.subset == "all")
            & (table.split == "strict")
            & (table.test.isin(["first", "fire", "same", "same_long"]))
            & (table.model == "role"),
            ["test", "ref", "n", "events", "err", "prev", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
