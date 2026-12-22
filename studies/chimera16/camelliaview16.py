"""Camellia. Forecast delayed help after a teammate takes a fresh gun hit.

Development injury replays. Use every Salal injury with a living shooter,
at least one living teammate of the recipient, and agreement between death
logs and the live roster at impact. Include lethal and nonlethal cases.
Every candidate is a surviving teammate, never the victim. No future
eligibility tests, including when the round ends early. Repeated pauses
from one engagement can overlap.

Fixed primary: name-level delayed hit and survival. The candidate must
stay out of firearm exchanges (no own discharge or opposing gun HP either
way) and alive in ticks 1..63, deal opposing gun HP in ticks 64..192
and survive through tick 192 or round end if earlier. A candidate may
already have fired by the injury pause. This is a one-second gap after
the forecast, not necessarily a new fight. Require at least one helper,
but score every candidate, including bystanders. Compare staged ridge
against direct ridge using the same inputs, summing marginal Brier over
all eligible players per injury. The stages are probability of waiting,
probability of a later hit given waiting, and survival given both. Fit
conditional stages only on training rows then integrate for every holdout.

Also predict later hits without survival, same-attacker hits with survival,
whether the team gains a net casualty advantage after the pause while the
candidate succeeds, and whether a successful candidate's side wins. These
are separate joint labels, with no claim of coordinated help or causality.
Team gain counts deaths strictly after impact through +192. Only the
same-attacker outcome requires hitting the original shooter. No target
identity enters the model. Through-impact health, gear, movement, gaze,
anonymous pulse estimates and screen contacts assume shared friendly
telemetry. Opposing alive counts are public. No hidden opponent position
or actual future timing in inputs. Fresh injury sampling uses demo events.
Nominal screen contact uses Salal map, smoke, field-of-view and flash
proxies. Step and gun flags approximate ranges 1100 and 2000 units,
suppressing 125ms bins with an in-range friendly emitter. These cannot
establish what was heard, seen or communicated.

Fit each stage with the same feature variant. Base uses roster, weapon,
sight, friendly shots, pose and pooled teammate cues and motion. Move
adds own latest quarter-second motion. Full adds own pulses. Prior and
Swap shift motion back a quarter-second and cycle it across eligible
helpers. Old and Peer do the same for listener pulses. Silent removes
team and individual pulse features. Noeye omits screen observations.
Interact includes nonlinear proximity, sight, readiness and motion terms,
Curve drops motion interactions. Oldact and Wrongact replace motion and
its interactions by prior or cyclically permuted motion. Mute, Step and
Gun use neither pulse channel, steps only and guns only. Oldcue and
Wrongcue replace personal pulses with older or peer pulses.

Walls probes static access to the ally, three points along their gaze
and a fan around the helper's current bearing. Forward also probes those
lines after extrapolating the last quarter-second horizontal motion for
one second unless the eye-level path hits a wall. Reverse, Other, Before
reverse this projection or use peer or earlier movement. Probes ignore
dynamic visibility. Use final living victim pose for fatal injuries, most
recent pre-impact sight sample at -8 for that victim.

Two_choices calls nominate two players on clocks with at least two
candidates using independent approximate union probabilities. Compare
either being correct with the nearest two on those same first calls.
Long means at least 1.5s lead. Choice compares single nominations to
Full Stage on matched calls. Positive gain favors the row model. Contrast
compares helpers with an anonymous potential step during the latest
quarter second to others on the same injury, averaging within each group
and then over injuries with both. Residual subtracts Gun Stage's predicted
difference. Fresh requires no such pulse in the previous quarter second
for either group. Matched and Tight also take the closest pair in each
Freshquiet episode with absolute differences at most 200 and 100 units in
distance to the victim. Tight also requires same ammo/reload/flash readiness
and approach within 0.5 scaled quarter-second units (27.5 units).
Quiet requires no own gunfire in 32 ticks and no screen
at the pause. Differences are observational. No multiplicity adjustment.
Series intervals hold fits fixed. Strict excludes teams, event and map,
Teams allows shared maps, Maps excludes only the tested map. All panels
overlap. Gains favor the named model except for calibration where gain
is observed minus predicted. A first alert takes the earliest threshold
crossing per round across both teams, then the highest score. Ties by
input order. Times in seconds from the pause. No reserved data used.
"""

import numpy as np
import pandas as pd
from exactbridge16 import partners
from history16 import OUT, development
from rotateroute16 import bootstrap
from zephyrview16 import eye, gaze, unit


def norm(x):
    return np.linalg.norm(x, axis=-1)


def load():
    with np.load(OUT / "salalbank-local.npz") as f:
        t = {k: f[k] for k in ["e", "r", "clock", "order", "hero", "ally", "j", "i", "dt", "won", "live"]}
        t["pose"] = f["pos"][:, :5, :4].astype(float)
        t["g"] = f["geom"][:, :4, :5]
        t["sig"] = f["signal"][:, :5, :4].astype(float)
        t["elapsed"] = f["context"][:, 1]
    with np.load(OUT / "refugegrid-local.npz") as z:
        np.testing.assert_array_equal(z["tick"][t["e"]], t["clock"])
        t["pre"] = z["x"][t["e"], 4, t["j"]]
        assert (t["pre"][:, 5] > 0).all()
    n = len(t["r"])
    h, i = np.where(t["ally"])
    table = np.full((n, 5), -1)
    table[h, i] = np.arange(len(i))
    options = (i[:, None] + np.arange(1, 6)) % 5
    order = table[h[:, None], options]
    peer = order[np.arange(len(h)), (order >= 0).argmax(1)]
    t.update(h=h, k=i, slot=t["order"][h, i], peer=peer)
    assert t["ally"].any(1).all()
    assert (t["slot"] != t["j"][h]).all()
    return t


def truth(t):
    raw = np.load(OUT / "popfire-local.npz")["events"]
    ok = (
        (raw[:, 4] == 1)
        & (raw[:, 2] >= 0)
        & (
            (raw[:, 5] == 2)
            | ((raw[:, 5] == 0) & (raw[:, 3] >= 0) & (raw[:, 3] // 5 != raw[:, 2] // 5) & (raw[:, 6] > 0))
        )
    )
    raw = raw[ok]
    n = len(t["r"])
    fire, out, hit, answer = np.full((4, n, 10), 999)
    lo, hi = np.searchsorted(raw[:, 0], [t["r"], t["r"] + 1])
    for a, (left, right) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, _, kind, _ = raw[left:right].T
        delta = tick - t["clock"][a]
        future = (delta > 0) & (delta <= 192)
        injury = (kind == 0) & future
        assert ((delta == 0) & (kind == 0) & (j == t["j"][a]) & (i == t["i"][a])).any()
        for array, slot, mask in [
            (fire, i, (kind == 2) & future),
            (out, i, injury),
            (hit, j, injury),
            (answer, i, injury & (j == t["i"][a])),
        ]:
            np.minimum.at(array[a], slot[mask], delta[mask])
    h, i = t["h"], t["slot"]
    wait = np.minimum.reduce([fire[h, i], out[h, i], hit[h, i], t["dt"][h, t["k"]]]) >= 64
    strike = out[h, i] <= 192
    alive = t["dt"][h, t["k"]] > 192
    late = wait & strike
    success = late & alive
    same = success & (answer[h, i] <= 192)
    dead = (t["dt"] > 0) & (t["dt"] <= 192)
    net = dead[:, 5:].sum(1) - dead[:, :5].sum(1)
    assert (out[h, i][late] >= 64).all()
    t.update(delay=out[h, i], early=~wait, net=net[h], answer=answer[h, i], alive=alive)
    return dict(
        wait=wait,
        late=late,
        safe=success,
        same=same,
        plus=success & (net[h] > 0),
        win=success & t["won"][h].astype(bool),
        clean=success & (hit[h, i] > 192),
    )


def projections(d, t, x, ally):
    """Rays use only possible lines from the helper and ally. No enemy poses."""
    from pathlib import Path

    from sight16 import TriangleMesh, clear, rtcore_scene

    h = t["h"]
    n = len(h)
    start = eye(x[:, 3])
    center = eye(ally)[h]
    heading = gaze(x[:, 3])
    axis = gaze(ally)[h]
    vel = x[:, 3, :3] - x[:, 1, :3]
    past = x[:, 1, :3] - x[:, 0, :3]
    increments = np.stack([vel, -vel, past, vel[t["peer"]]], axis=1)
    increments[:, :, 2] = 0
    increments /= np.maximum(1, norm(increments) / 65)[:, :, None]
    target = start[:, None] + 4 * increments
    # If an eye-level wall blocks the projected movement, hold position.
    ang = np.deg2rad([-55, -20, 0, 20, 55])
    direction = np.deg2rad(x[:, 3, 3])[:, None] + ang
    fan = np.stack([np.cos(direction), np.sin(direction), np.zeros_like(direction)], axis=2)
    probes = np.concatenate([fan * 320, fan * 900], axis=1)
    markers = np.concatenate(
        [center[:, None], center[:, None] + axis[:, None] * np.array([250, 600, 1100])[None, :, None]], axis=1
    )
    access = np.empty((n, 5, 4), bool)
    space = np.empty((n, 5, 10), bool)
    movable = np.zeros((n, 4), bool)
    for m, ix in d.iloc[t["r"][h]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{m}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)

        def test(a, b, scene=scene):
            a, b = np.broadcast_arrays(a, b)
            return clear(scene, a.reshape(-1, 3), b.reshape(-1, 3)).reshape(a.shape[:-1])

        movable[ix] = (norm(increments[ix]) < 1) | test(start[ix, None], target[ix])
        moved = np.where(movable[ix, :, None], target[ix], start[ix, None])
        source = np.concatenate([start[ix, None], moved], axis=1)
        mutual = test(center[ix, None], markers[ix])
        mutual[:, 0] = True
        access[ix] = test(source[:, :, None], markers[ix, None]) & mutual[:, None]
        space[ix] = test(source[:, :, None], source[:, :, None] + probes[ix, None])
        del mesh, scene, tri
    near = space[:, :, :5].mean(2)
    far = space[:, :, 5:].mean(2)
    direct = space[:, :, [2, 7]].mean(2)
    watch = access[:, :, 1:].mean(2)
    aligned = (heading * unit(center + axis * 600 - start)).sum(1)
    base = np.c_[
        near[:, 0], far[:, 0], direct[:, 0], watch[:, 0], access[:, 0, 0], aligned * watch[:, 0], near[:, 0] * far[:, 0]
    ]

    def forecast(k):
        approach = norm(target[:, k - 1] - center) - norm(start - center)
        return np.c_[
            movable[:, k - 1],
            (approach / 250) * movable[:, k - 1],
            near[:, k],
            far[:, k],
            direct[:, k],
            watch[:, k],
            access[:, k, 0],
            aligned * watch[:, k],
            (near[:, k] - near[:, 0]) > 0.25,
            (watch[:, k] > 0) & (watch[:, 0] == 0),
            (direct[:, k] == 0) & (direct[:, 0] > 0),
        ]

    return dict(walls=base, forward=forecast(1), reverse=forecast(2), before=forecast(3), other=forecast(4))


def design(d, t):
    h, i, j = t["h"], t["k"], t["hero"]
    live = t["live"][:, :5]
    n = len(h)
    event = np.arange(len(live))

    def pooled(v):
        z = np.zeros((len(live), v.shape[1]))
        np.add.at(z, h, v)
        return z[h] / t["ally"].sum(1)[h, None]

    p = t["pose"]
    # If a past pose is missing, hold the next observed friendly pose.
    for step in [2, 1, 0]:
        m = live & (p[:, :, step, 5] <= 0)
        p[:, :, step][m] = p[:, :, step + 1][m]
    last = np.where(live[event, j], 3, 2)
    ally = p[event, j, last]
    ally[last == 2] = t["pre"][last == 2]
    assert (ally[:, 5] > 0).all()
    x = p[h, i]
    own = x[:, 3]
    me = eye(own)
    other = eye(ally)[h]
    focus = other + gaze(ally)[h] * 600
    gap = norm(me - other)
    weight = np.exp(-gap / 500)
    axis = unit(focus - me)
    aim = gaze(own)

    def dot(x, y):
        return (x * y).sum(1)

    mark = dot(aim, axis)
    pose = np.c_[
        gap / 1200,
        weight,
        gap < 400,
        gap < 800,
        mark,
        mark > 0.9,
        dot(aim, unit(other - me)),
        dot(aim, gaze(ally)[h]),
        norm(focus - me) / 1200,
    ]
    team = live.sum(1)
    rival = t["live"][:, 5:].sum(1)
    clock = t["elapsed"]
    combat = t["sig"][:, :, :, 0]
    lastshot = combat[:, :, 2:].sum(2)
    now = combat.sum(2)
    roster = np.c_[
        t["j"] < 5,
        clock,
        clock**2,
        team / 5,
        rival / 5,
        (team - rival) / 5,
        team > rival,
        rival == 1,
        t["ally"].sum(1) == 1,
        last == 2,
        ally[:, 5] / 100,
        ally[:, 7] / 5000,
        ally[:, 14] > 0,
        now[event, j],
        (p[:, :, 3, 5] * live).sum(1) / 500,
        (p[:, :, 3, 7] * live).sum(1) / 25000,
    ]
    ready = (own[:, 8] > 0) & (own[:, 9] == 0) & (own[:, 14] <= 0)
    kit = np.c_[
        own[:, 5] / 100,
        own[:, 6] / 100,
        own[:, 7] / 5000,
        own[:, 8].clip(0, 30) / 30,
        own[:, 9:12],
        own[:, 14] > 0,
        ready,
        own[:, 5] < 40,
        abs(own[:, 4]) / 45,
        now[h, i],
        lastshot[h, i],
        now[h, i] > 0,
        p[h, i, 0, 5] > own[:, 5],
        t["sig"][h, i, :, 1].sum(1),
    ]
    geom = t["g"]
    screen = geom[:, :, :, 5:, 3] > 0
    seen = screen[h, 3, i].any(1)
    shared = screen[event, last, j]
    vision = np.c_[
        screen[h, :, i].any(2),
        screen[h, 3, i].sum(1),
        geom[h, 3, i, 5:, 6:].max(1),
        shared.any(1)[h],
        (shared[h] & screen[h, 3, i]).any(1),
        seen * ready,
        pooled(np.c_[seen]),
    ]

    def motion(b, a):
        old = x[:, b]
        new = x[:, a]
        delta = (new[:, :3] - old[:, :3]) / 55
        turn = (new[:, 3] - old[:, 3]) * np.pi / 180
        approach = dot(delta, axis)
        speed = norm(delta)
        return np.c_[
            speed,
            speed > 0.7,
            speed < 0.2,
            approach,
            dot(delta, unit(other - me)),
            dot(delta, aim),
            np.sin(turn),
            np.cos(turn),
            dot(gaze(new) - gaze(old), axis),
            approach * weight,
            approach * mark,
            speed * ready,
            np.exp(-norm(other - me - delta * 165) / 500),
        ]

    shift = motion(1, 3)
    prior = motion(0, 1)
    pulse = t["sig"][h, i, :, 4:]

    def sound(k):
        v = pulse[:, k : k + 2, :]
        b = v.any(1)
        return np.c_[v.reshape(n, 4), b, b * weight[:, None], b * ready[:, None], b * mark[:, None]]

    fresh = sound(2)
    stale = sound(0)
    group = pooled(np.c_[fresh[:, :6], stale[:, :6]])
    base = np.c_[np.ones(n), roster[h], pose, kit, pooled(np.c_[shift[:, :4], ready, now[h, i] > 0])]
    blocks = dict(
        base=base,
        eye=vision,
        team=group,
        move=shift,
        prior=prior,
        swap=shift[t["peer"]],
        full=fresh,
        peer=fresh[t["peer"]],
        old=stale,
    )
    blocks.update(projections(d, t, x, ally))
    # Smooth interaction bases for an observed but not yet committed helper.
    waiting = (now[h, i] == 0) & ~seen
    reserve = np.c_[
        weight**2,
        np.exp(-gap / 1400),
        weight * waiting,
        weight * ready,
        weight * seen,
        weight * mark,
        weight * (last[h] == 2),
        mark * ready,
        abs(mark),
        ready * waiting,
        ready * seen,
        shift[:, 0] * waiting,
        shift[:, 3] * waiting,
        shift[:, 3] * ready,
        shift[:, 3] * seen,
        shift[:, 0] * weight,
        shift[:, 0] * mark,
        weight * clock[h],
        weight * now[h, i],
        seen * now[h, i],
    ]
    blocks["curve"] = reserve[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 18, 19]]

    def action(v):
        return np.c_[
            v[:, 0] * waiting, v[:, 3] * waiting, v[:, 3] * ready, v[:, 3] * seen, v[:, 0] * weight, v[:, 0] * mark
        ]

    blocks.update(action=action(shift), prior_action=action(prior), wrong_action=action(shift[t["peer"]]))
    # Mask one acoustic channel in both pooled and personal inputs.
    for kind, offset in [("step", 0), ("gun", 1)]:
        blocks[kind] = np.c_[group[:, offset::2], fresh[:, offset::2]]
    cols = {}
    cursor = 0
    for key, v in blocks.items():
        cols[key] = np.arange(cursor, cursor + v.shape[1])
        cursor += v.shape[1]
    M = np.column_stack(list(blocks.values())).astype(float)
    assert np.isfinite(M).all()

    def form(seq):
        return np.concatenate([cols[k] for k in seq.split()])

    forms = dict(
        base=form("base eye team"),
        move=form("base eye team move"),
        full=form("base eye team move full"),
        swap=form("base eye team swap full"),
        prior=form("base eye team prior full"),
        peer=form("base eye team move peer"),
        old=form("base eye team move old"),
        silent=form("base eye move"),
        noeye=form("base team move full"),
    )
    forms["walls"] = form("base eye team move full walls")
    for key in ["forward", "reverse", "other", "before"]:
        forms[key] = form("base eye team move full walls " + key)
    forms["interact"] = form("base eye team move full curve action")
    forms["curve"] = form("base eye team move full curve")
    forms["oldact"] = form("base eye team prior full curve prior_action")
    forms["wrongact"] = form("base eye team swap full curve wrong_action")
    forms["mute"] = form("base eye move curve action")
    forms["gun"] = form("base eye move curve action gun")
    forms["step"] = form("base eye move curve action step")
    forms["oldcue"] = form("base eye team move old curve action")
    forms["wrongcue"] = form("base eye team move peer curve action")
    t.update(
        gap=gap,
        ready=ready,
        quiet=~seen & (now[h, i] == 0),
        seen=seen,
        down=last[h] == 2,
        approach=shift[:, 3],
        pulse=fresh[:, :4].sum(1),
    )
    return M, forms


def folds(d, r, key):
    if key == "maps":
        arena = d["map"].to_numpy()[r]
        return [(arena != m, arena == m) for m in np.unique(arena)]
    return list(partners(d, r, 0, "both", key == "strict"))


def forecasts(d, t, x, forms, y):
    # Share sufficient statistics and matrix solves across response labels.
    r = t["r"][t["h"]]
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(group, return_index=True, return_inverse=True)
    blocks = [np.flatnonzero(g == j) for j in range(len(ix))]
    targets = np.column_stack(list(y.values())).astype(float)
    stages = {"direct": np.ones(len(r), bool), "wait": y["wait"], "late": y["late"]}
    cache = {}
    for stage, mask in stages.items():
        gram = []
        goals = []
        for k in blocks:
            keep = k[mask[k]]
            z = x[keep]
            gram.append(z.T @ z)
            goals.append(z.T @ targets[keep])
        cache[stage] = np.stack(gram), np.stack(goals)
    for split in ["strict", "teams", "maps"]:
        tests = (
            forms
            if split == "strict"
            else {k: forms[k] for k in ["full", "forward", "walls", "interact", "curve", "mute", "gun", "step"]}
        )
        result = {name: {s: np.zeros_like(targets) for s in stages} for name in tests}
        loop = folds(d, r[ix], split)
        np.testing.assert_array_equal(sum(te.astype(int) for _, te in loop), np.ones(len(ix)))
        for tr, te in loop:
            rows = np.concatenate([blocks[k] for k in np.flatnonzero(te)])
            for stage, (gram, goals) in cache.items():
                sig = gram[tr].sum(0)
                dst = goals[tr].sum(0)
                for name, c in tests.items():
                    reg = np.eye(len(c)) * 30
                    reg[0, 0] = 0
                    coef = np.linalg.solve(sig[np.ix_(c, c)] + reg, dst[c])
                    result[name][stage][rows] = (x[np.ix_(rows, c)] @ coef).clip(0, 1)
        pred = {}
        for name, parts in result.items():
            direct = parts["direct"]
            wait = direct[:, 0, None]
            two = wait * parts["wait"]
            three = two[:, 1, None] * parts["late"]
            three[:, :2] = two[:, :2]
            two[:, 0] = direct[:, 0]
            three[:, 0] = direct[:, 0]
            for variant, v in [("direct", direct), ("two", two), ("stage", three)]:
                pred[name + "_" + variant] = dict(zip(y, v.T, strict=True))
        yield split, pred


def first(r, tick, score, mask):
    ids = np.flatnonzero(mask)
    k = ids[np.lexsort((ids, -score[ids], tick[ids], r[ids]))]
    return k[np.r_[True, np.diff(r[k]) != 0]] if len(k) else k


def evaluate(d, t, y, split, p, rows):
    h = t["h"]
    r = t["r"][h]
    tick = t["clock"][h]
    n = len(t["r"])
    seq = np.arange(n)
    initial = first(t["r"], t["clock"], np.zeros(n), np.ones(n, bool))
    allrows = np.ones(len(h), bool)
    first_set = np.isin(h, initial)

    def by_event(val):
        return np.bincount(h, val, minlength=n)

    scopes = {
        "all": allrows,
        "first": first_set,
        "fatal": t["down"],
        "nonfatal": ~t["down"],
        "quiet": t["quiet"],
        "multi": t["ally"].sum(1)[h] > 1,
    }
    if split != "strict":
        scopes = {"all": allrows}
    for scope, eligible in scopes.items():
        ids = np.unique(h[eligible])
        stats = bootstrap(d, t["r"][ids])
        for label, out in y.items():
            if label == "wait" or (scope != "all" and label != "safe"):
                continue
            refs = ["full_direct"]
            if label in ("safe", "same") and scope == "all":
                refs.extend(["full_stage", "forward_stage", "interact_stage", "interact_direct"])
            for ref in refs:
                models = (
                    ["full_stage", "full_two"]
                    if ref == "full_direct"
                    else [name for name in p if name.endswith("_stage") and name != ref]
                )
                if ref == "forward_stage":
                    models = [v + "_stage" for v in ["walls", "reverse", "other", "before"] if v + "_stage" in p]
                if ref == "interact_stage":
                    models = [
                        v + "_stage"
                        for v in ["curve", "oldact", "wrongact", "mute", "gun", "step", "oldcue", "wrongcue"]
                        if v + "_stage" in p
                    ]
                if ref == "interact_direct":
                    models = ["interact_stage", "interact_two", "full_direct", "curve_direct"]
                if ref == "full_stage":
                    models = [
                        key
                        for key in models
                        if key.split("_")[0]
                        not in ("curve", "oldact", "wrongact", "mute", "gun", "step", "oldcue", "wrongcue")
                    ]
                for key in [ref, *models]:
                    if key == ref and ref != "full_direct":
                        continue
                    a = p[key][label]
                    b = p[ref][label]
                    loss = by_event(eligible * (out - a) ** 2)[ids]
                    base = by_event(eligible * (out - b) ** 2)[ids]
                    # Fractional sharing among exact ties for top score.
                    best = np.full(n, -np.inf)
                    np.maximum.at(best, h[eligible], a[eligible])
                    tie = eligible & (best[h] == a)
                    wins = (by_event(tie & out)[ids] / by_event(tie)[ids]).sum()
                    rows.append(
                        dict(
                            split=split,
                            test="brier",
                            scope=scope,
                            label=label,
                            model=key,
                            ref=ref,
                            n=len(ids),
                            slots=eligible.sum(),
                            events=(by_event(eligible & out) > 0).sum(),
                            hits=wins,
                            brier=loss.mean(),
                            pred=a[eligible].mean(),
                            rate=out[eligible].mean(),
                            **stats(base - loss),
                        )
                    )
    total = len(np.unique(r))
    for label in ["safe", "same", "plus"]:
        if label != "safe" and split != "strict":
            continue
        for model in ["full_direct", "full_stage", "forward_stage", "interact_stage", "interact_direct"]:
            value = p[model][label]
            cutoffs = [0.10, 0.15, 0.2, 0.25] if label == "safe" else [0.06, 0.10, 0.15]
            for cutoff in cutoffs:
                k = first(r, tick, value, value >= cutoff)
                if len(k) < 12:
                    continue
                correct = k[y[label][k]]
                lag = t["answer" if label == "same" else "delay"][correct]
                rows.append(
                    dict(
                        split=split,
                        test="calls",
                        scope="all",
                        label=label,
                        model=model,
                        n=len(k),
                        rounds=total,
                        hits=len(correct),
                        pred=value[k].mean(),
                        rate=y[label][k].mean(),
                        cut=cutoff,
                        lead=np.median(lag) / 64 if len(lag) else np.nan,
                        same=y["same"][k].sum(),
                        plus=y["plus"][k].sum(),
                        roundwin=y["win"][k].sum(),
                        early=t["early"][k].sum(),
                        **bootstrap(d, r[k])(y[label][k] - value[k]),
                    )
                )
                if split == "strict" and model == "full_stage" and label == "safe" and cutoff == 0.15:
                    for eligible in [y["same"] & y["plus"], ~y["safe"]]:
                        v = k[eligible[k]]
                        if len(v):
                            a = v[value[v].argmax()]
                            print(
                                "case r,tick,i,j,p,gap,approach,pulse,early,delay,answer,alive,net,won",
                                r[a],
                                tick[a],
                                t["slot"][a],
                                t["j"][h[a]],
                                value[a],
                                t["gap"][a],
                                t["approach"][a],
                                t["pulse"][a],
                                t["early"][a],
                                t["delay"][a],
                                t["answer"][a],
                                t["alive"][a],
                                t["net"][a],
                                t["won"][h[a]],
                            )
    if split == "strict":
        # Compare methods on the same first-per-round risk set at realistic call times.
        for cutoff in [0.10, 0.15, 0.20, 0.25]:
            score = p["full_stage"]["safe"]
            ix = first(r, tick, score, score >= cutoff)
            if len(ix) < 12:
                continue
            for model, s in [
                ("direct", p["full_direct"]["safe"]),
                ("nearest", -t["gap"]),
                ("motion", p["move_stage"]["safe"]),
                ("full", score),
            ]:
                idx = first(h, tick, s, allrows)
                np.testing.assert_array_equal(h[idx], seq)
                k = idx[h[ix]]
                rows.append(
                    dict(
                        split=split,
                        test="choice",
                        scope="all",
                        label="safe",
                        model=model,
                        n=len(k),
                        hits=y["safe"][k].sum(),
                        rate=y["safe"][k].mean(),
                        cut=cutoff,
                        **bootstrap(d, r[k])(y["safe"][k].astype(float) - y["safe"][ix]),
                    )
                )


def options(t, score):
    """Up to two nominees per pause, ties to lower slot, with dummy when solo."""
    h = t["h"]
    k = np.lexsort((t["slot"], -score, h))
    order = np.arange(len(k)) - np.searchsorted(h, h)
    top = np.full((len(t["r"]), 2), -1)
    top[h[k[order < 2]], order[order < 2]] = k[order < 2]
    assert (top[:, 0] >= 0).all()
    return top


def pairs(d, t, y, p, rows):
    valid = t["ally"].sum(1) >= 2
    for label, cuts in [("safe", [0.20, 0.25, 0.30]), ("same", [0.10, 0.15, 0.20])]:
        value = p["full_stage"][label]
        top = options(t, value)
        prob = 1 - (1 - value[top]).prod(1)
        for cut in cuts:
            idx = first(t["r"], t["clock"], prob, valid & (prob >= cut))
            if len(idx) < 12:
                continue
            pair = top[idx]
            correct = y[label][pair].any(1)
            wait = t["answer"] if label == "same" else t["delay"]
            times = np.where(y[label][pair], wait[pair], 999).min(1)
            near = options(t, -t["gap"])[idx]
            other = y[label][near].any(1)
            late = (times < 999) & (times >= 96)
            rows.append(
                dict(
                    split="strict",
                    test="two_choices",
                    scope="multi",
                    label=label,
                    model="full_stage",
                    ref="nearest",
                    n=len(idx),
                    rounds=len(np.unique(t["r"][valid])),
                    hits=correct.sum(),
                    pred=prob[idx].mean(),
                    rate=correct.mean(),
                    cut=cut,
                    mean_near=other.mean(),
                    lead=np.median(times[correct]) / 64 if correct.any() else np.nan,
                    long=late.sum(),
                    same=y["same"][pair].any(1).sum(),
                    plus=y["plus"][pair].any(1).sum(),
                    roundwin=y["win"][pair].any(1).sum(),
                    **bootstrap(d, t["r"][idx])(correct.astype(float) - other),
                )
            )
            if label == "safe" and cut == 0.25:
                flag = correct & y["same"][pair].any(1) & ~other
                for take in [flag, ~correct]:
                    if take.any():
                        k = np.flatnonzero(take)[prob[idx[take]].argmax()]
                        print(
                            "pair r,tick,candidates,near,p,safe,lead",
                            t["r"][idx[k]],
                            t["clock"][idx[k]],
                            t["slot"][pair[k]],
                            t["slot"][near[k]],
                            prob[idx[k]],
                            y[label][pair[k]],
                            times[k],
                        )


def contrasts(d, t, y, p, rows):
    h, i = t["h"], t["k"]
    cue = t["sig"][h, i, :, 4] > 0
    active = cue[:, 2:].any(1)
    recent = cue[:, :2].any(1)
    for name, ok in {
        "all": np.ones(len(h), bool),
        "quiet": t["quiet"],
        "fresh": ~recent,
        "freshquiet": ~recent & t["quiet"],
        "matched": ~recent & t["quiet"],
        "tight": ~recent & t["quiet"],
    }.items():
        left = active & ok
        right = ~active & ok
        if name in ("matched", "tight"):
            table = np.full((len(t["r"]), 5), -1)
            table[h, i] = np.arange(len(h))
            a, b = np.where(left[:, None] & (table[h] >= 0) & right[table[h]])
            b = table[h[a], b]
            gap = np.abs(t["gap"][a] - t["gap"][b])
            valid = gap <= 200
            if name == "tight":
                valid &= (
                    (gap <= 100)
                    & (t["ready"][a] == t["ready"][b])
                    & (np.abs(t["approach"][a] - t["approach"][b]) <= 0.5)
                )
            k = first(h[a], np.zeros(len(a)), -gap, valid)
            left[:] = False
            right[:] = False
            left[a[k]] = True
            right[b[k]] = True

        def total(v):
            return np.bincount(h, v, minlength=len(t["r"]))

        left_count, second = total(left), total(right)
        both = (left_count > 0) & (second > 0)
        ids = np.flatnonzero(both)
        if len(ids) < 25:
            continue
        stats = bootstrap(d, t["r"][ids])
        for key, u in dict(
            safe=y["safe"],
            same=y["same"],
            early=t["early"],
            distance=t["gap"],
            approach=t["approach"],
            survive=t["alive"],
        ).items():
            for ref in ["raw", "gun_stage", "interact_stage"] if key in ["safe", "same"] else ["raw"]:
                v = u if ref == "raw" else u - p[ref][key]
                l = total(v * left)[ids] / left_count[ids]
                r = total(v * right)[ids] / second[ids]
                rows.append(
                    dict(
                        split="strict",
                        test="contrast",
                        scope=name,
                        label=key,
                        model=ref,
                        n=len(ids),
                        rate=l.mean(),
                        other=r.mean(),
                        **stats(l - r),
                    )
                )


def main():
    t = load()
    d = development()[0]
    y = truth(t)
    x, forms = design(d, t)
    rows = []
    for split, p in forecasts(d, t, x, forms, y):
        evaluate(d, t, y, split, p, rows)
        if split == "strict":
            pairs(d, t, y, p, rows)
            contrasts(d, t, y, p, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "camelliaview.csv", index=False, float_format="%.8f")
    print(
        df.query("test=='brier' and scope=='all' and label=='safe' and split=='strict'")[
            ["split", "model", "n", "events", "hits", "brier", "gain", "low", "high"]
        ].to_string(index=False)
    )
    print(
        df.query("test=='calls' and label=='safe' and split=='strict'")[
            ["model", "cut", "n", "rounds", "hits", "pred", "rate", "lead", "same", "plus", "early"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
