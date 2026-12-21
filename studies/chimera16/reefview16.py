"""Half-second updates following potential step cues. Development only.

Start at regular preplant pauses. The observer must be quiet over the
preceding second (no discharge, HP loss or sampled enemy on the potential
screen). The actual forecast is 32 ticks LATER. Require a live observer
and at least one tick remaining then. A plant in the interim does not
invalidate a forecast. Reuse coveview16 personal gear, movement, assumed
friendly telemetry and step cues frozen at the original pause. Cue means
anonymous in-range step activity in the last half second with no known
friendly step in that same 125ms bin. Fresh also requires no excess cues
in the earlier 1.5s. This does not establish hearing or causation.

All updates end at the new forecast clock. No opponent positions,
identities, enemy damage dealt, or future states enter a predictor.
Health and shot updates include self and teammates only. No new sight
or step information is added during the update. Armament is frozen.
One missing pose frame at +32 uses +31 (bayview16). Heading is planar.
Cover proxies ask whether a living ally faces a point 800 units ahead
of the observer. They cannot establish visibility or actual crossfire.

Outcomes are recalculated from event logs, not shifted first-hit labels,
so a second hit from the same shooter is retained. In ticks +33 through
+128 or round end, first and exposed mean outgoing vs incoming firearm
HP damage first (ties neither), clean means outgoing first and no death,
contact means strict first either way, kill and death include all weapons.
Direction is fitted separately among actual strict exchanges, descriptive
only. Net uses signed outcome and squared error. Early terminations with
no event remain negatives. Separate grouped refits exclude test teams,
tournament and map, with series bootstrap intervals holding fits fixed.
Positive loss reduction favors model. Intervals are not simultaneous.

All scopes use quiet starters. Still means cue and no discharge or HP
loss through the update, isolated or untouched applies that to the whole
team. Peer requires a live teammate, ready a loaded gun at the original
pause and no recorded blindness there. Frozen is coveview16 support,
hp adds health changes, update adds shots, actual adds two quarters of
motion, including deceleration, yaw and cover. Wrong substitutes the
next living ally's motion when possible. Lag uses the observer's previous
half second. Pair adds cue-motion interactions. Mis and stale substitute
the wrong or earlier motions only in those interactions. Contrast rows
are descriptive rates vs nonactors, estimate and expected are respective
update forecasts. Brake means >31.25 horizontal units traveled then
<15.625 by quarter. Steady is <15.625 and <=5 degrees final yaw change.
Turn is >=20 degrees net. Cover is proximity-weighted alignment >0.3.

Conditional and factored use a second, compact ridge direction model,
trained on strict contact in training series. It predicts all held
clocks. Tiny starts with personal and ally context, lite updates HP and
gunfire. Self_only and team_only update one group's telemetry. Dynamic
adds eight own movement and cover features. Other and earlier substitute
another living ally where available or the previous half second.
Factored multiplies signed direction by the actual model's probability
of contact. No_motion instead pairs lite with update contact, no_action
pairs tiny with frozen. Direct is the difference of the actual model's
two first-damage probabilities. Net_kill subtracts death from any kill.

Alerts use first actual contact forecast >=.20 per player-round per scope.
Advantage and danger split those by dynamic conditional direction >=.60
or <=.40. Delayed requires an exchange >=32 ticks after the forecast.
Gain for these rows is observed first minus incoming rate. Expected is its
forecast. All arms use the same available information through the clock.

Static map probes cast rays at 58 units above feet in a horizontal fan
around the observer's yaw, ignoring smoke, players, crouch and pitch.
Current adds the latest fan, origin uses the initial fan, fixed uses
initial yaw at current position, reverse looks backwards. Change measures
opening on the central ray. Walk holds initial yaw and swing holds initial
position, backwards reverses both yaws, previous uses prior half second.
Opening rows require initial distance <150 and final >=600, or maintained
>=600 at both ends. Gain is outcome minus actual forecast. Expected is
the change model forecast. Residuals do not imply benefit from a peek.
"""

import numpy as np
import pandas as pd
from bayview16 import fit, future, wrap
from coveview16 import design
from defuseaudit16 import round_limits
from gapfresh16 import rotate
from history16 import OUT, development
from rotateroute16 import bootstrap


def events(d):
    """Pre/post boundary by tick with cross-checks against separate caches."""
    log = np.load(OUT / "popfire-local.npz")["events"]
    log = log[(log[:, 4] == 1) & (log[:, 2] >= 0) & np.isin(log[:, 5], [0, 2])]
    tick = d.seconds.to_numpy(int) * 64
    for (s, name), ix in d.groupby(["series", "demo"]).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / f"{s}_{name}.npz")["rounds"]
        tick[ix] += bounds[d["round"].to_numpy()[ix] - 1, 0]
    hits = np.full((len(d), 2, 10, 10), 999, np.int16)
    shots = np.zeros((len(d), 2, 10), int)
    for ix in d.groupby(["series", "demo", "round"]).indices.values():
        a, b = np.searchsorted(log[:, 0], [ix.min(), ix.min() + 1])
        _, clock, i, j, _, kind, hp = log[a:b].T
        delta = clock[None, :] - tick[ix, None]
        u, e = np.where((delta > 0) & (delta <= 128))
        lag = delta[u, e]
        k = ix[u]
        q = (kind[e] == 0) & (hp[e] > 0) & (j[e] >= 0) & (i[e] // 5 != j[e] // 5)
        np.minimum.at(hits, (k[q], (lag[q] > 32).astype(int), i[e[q]], j[e[q]]), lag[q])
        q = (kind[e] == 2) & (lag <= 32)
        np.add.at(shots, (k[q], (lag[q] > 16).astype(int), i[e[q]]), 1)
    old = np.load(OUT / "gunlabels-local.npy")[..., 0]
    np.testing.assert_array_equal(hits.min(1), np.where((old > 0) & (old <= 128), old, 999))
    fire = np.load(OUT / "nextfire-local.npy")
    np.testing.assert_array_equal(shots.any(1), (fire > 0) & (fire <= 32))
    return hits[:, 1], shots


def targets(t, hits):
    r, i = t["r"], t["i"]
    out = hits[r, i].min(1)
    inc = hits[r, :, i].min(1)
    assert np.minimum(out, inc).min() > 32
    data = np.load(OUT / "outcomes-local.npz")
    when = data["when"][r]
    who = data["who"][r]
    post = (when > 32) & (when <= 128)
    kill = ((who == i[:, None]) & post & (np.arange(10) // 5 != i[:, None] // 5)).any(1)
    death = post[np.arange(len(i)), i]
    assert not ((when[np.arange(len(i)), i] > 0) & (when[np.arange(len(i)), i] <= 32)).any()
    t["late"] = (np.minimum(out, inc) >= 64) & (out != inc)
    first = out < inc
    exposed = inc < out
    return dict(
        contact=first | exposed,
        first=first,
        exposed=exposed,
        clean=first & ~death,
        kill=kill,
        death=death,
        late_clean=first & ~death & (out >= 64),
        late_hit=exposed & (inc >= 64),
    )


def fans(d, t, old, now, past):
    """Fixed-height horizontal rays into the static map without any players."""
    from forkangle16 import Angles

    def probe(scene, pos, yaw):
        a = np.deg2rad(yaw[:, None] + np.array([-60, -15, -3, 0, 3, 15, 60]))
        z = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], 2)
        origin = np.repeat(pos[:, :3] + [0, 0, 58], a.shape[1], 0)
        dist = scene.run(origin.astype("f"), z.reshape(-1, 3).astype("f"), query="DISTANCE")
        m = dist.reshape(a.shape).clip(0, 1500) / 1500
        mid = m[:, 3]
        near = m[:, [2, 4]]
        broad = m[:, [0, 1, 5, 6]]
        return np.c_[mid, near.mean(1), broad.mean(1), mid < 0.1, abs(near[:, 0] - near[:, 1]), mid - broad.max(1)]

    r = t["r"]
    bank = np.zeros((len(r), 7, 6))
    for name, idx in d.groupby("map").indices.items():
        k = np.flatnonzero(np.isin(r, idx))
        mesh = Angles(name, None)
        for a, (point, yaw) in enumerate(
            [
                (old, old[:, 3]),
                (now, now[:, 3]),
                (now, old[:, 3]),
                (now, now[:, 3] + 180),
                (old, now[:, 3]),
                (old, old[:, 3] + 180),
                (past, past[:, 3]),
            ]
        ):
            bank[k, a] = probe(mesh.scene, point[k], yaw[k])
        del mesh
    t["open_lane"] = bank[:, 1, 0] >= 0.4
    t["new_lane"] = t["open_lane"] & (bank[:, 0, 0] < 0.1)
    t["walk"] = (bank[:, 0, 0] < 0.1) & (bank[:, 2, 0] >= 0.4)
    t["swing"] = (bank[:, 0, 0] < 0.1) & (bank[:, 4, 0] >= 0.4)
    t["reverse"] = (bank[:, 5, 0] < 0.1) & (bank[:, 3, 0] >= 0.4)
    t["previous"] = (bank[:, 6, 0] < 0.1) & (bank[:, 0, 0] >= 0.4)
    t["maintained"] = (bank[:, 0, 0] >= 0.4) & t["open_lane"]
    return bank


def risk(d, h, pre, past, post, shots, t, base, forms):
    r, i = t["r"], t["i"]
    u = np.searchsorted(pre, r)
    j = 5 * (i // 5)[:, None] + (i[:, None] + np.arange(1, 5)) % 5
    live = post[:, 1, :, 4] > 0
    peer = rotate(live)[u, i]
    assert (live[u, i]).all()
    cue = t["step_now"]
    weapon = t["weapon"] & ~t["blind"]
    t["ready"] = weapon
    hp = h[r, -1, i, 5]
    loss = hp - post[u, 1, i, 4]
    assert loss.min() >= 0
    gun = shots[r, :, i]
    count = gun.sum(1)
    fired = count > 0
    ally_shot = shots[r[:, None], :, j].sum(2)
    ally_hp = h[r[:, None], -1, j, 5]
    now = post[u[:, None], 1, j, 4]
    ally_loss = ally_hp - now
    down = (ally_hp > 0) & (now == 0)
    t.update(
        fired_new=fired,
        hurt_new=loss > 0,
        still=~fired & (loss == 0),
        isolated=~fired & (loss == 0) & ~ally_shot.any(1) & ~ally_loss.any(1),
    )
    state = np.c_[loss / 100, loss > 0, (hp - loss) < 40, (ally_loss > 0).sum(1), ally_loss.sum(1) / 100, down.sum(1)]
    fire = np.c_[
        gun > 0,
        count.clip(max=5) / 5,
        fired,
        fired & (loss > 0),
        (ally_shot > 0).sum(1),
        ally_shot.sum(1).clip(max=8) / 8,
        fired & ally_shot.any(1),
        fired & cue,
    ]
    mid = h[pre, -1][:, :, [0, 1, 2, 3, 5]]

    def change(a, b, c, k):
        old = a[u, k]
        half = b[u, k]
        end = c[u, k]
        delta1 = half[:, :2] - old[:, :2]
        delta2 = end[:, :2] - half[:, :2]
        s1 = np.linalg.norm(delta1, axis=1) / 62.5
        s2 = np.linalg.norm(delta2, axis=1) / 62.5
        yaw1 = wrap(half[:, 3] - old[:, 3])
        yaw2 = wrap(end[:, 3] - half[:, 3])
        yaw = abs(wrap(end[:, 3] - old[:, 3]))
        head = np.deg2rad(end[:, 3])
        line = np.c_[np.cos(head), np.sin(head)]
        body = (delta2 * line).sum(1) / 62.5
        side = abs(line[:, 1] * delta2[:, 0] - line[:, 0] * delta2[:, 1]) / 62.5
        stop = s2 < 0.25
        settle = abs(yaw2) <= 5
        ready = stop & settle
        brake = (s1 > 0.5) & stop
        flip = (yaw1 * yaw2 < 0) & (abs(yaw1) > 5) & (abs(yaw2) > 5)
        # Facing a forward point in the observer's field is a geometric
        # proxy using allies alone. Recompute with control actor as well.
        slots = 5 * (k // 5)[:, None] + (k[:, None] + np.arange(1, 5)) % 5
        ally = c[u[:, None], slots]
        gap = ally[:, :, :2] - end[:, None, :2]
        near = np.exp(-np.linalg.norm(gap, axis=2) / 650) * (ally[:, :, 4] > 0)
        point = 800 * line[:, None, :] - gap
        angle = np.rad2deg(np.arctan2(point[:, :, 1], point[:, :, 0]))
        watch = np.exp(-abs(wrap(angle - ally[:, :, 3])) / 20)
        cover = (watch * near).max(1)
        return np.c_[
            s1,
            s2,
            s1 - s2,
            abs(s1 - s2),
            stop,
            brake,
            abs(yaw1) / 45,
            abs(yaw2) / 45,
            yaw / 45,
            settle,
            ready,
            flip,
            body,
            side,
            abs(body),
            side > 0.6,
            (yaw >= 20) & settle,
            (s1 > 0.5) & ready,
            near.max(1),
            cover,
            cover * ready,
        ]

    active = change(mid, post[:, 0], post[:, 1], i)
    wrong = change(mid, post[:, 0], post[:, 1], peer)
    before = change(past[:, 0], past[:, 1], mid, i)
    t.update(
        peer=peer != i,
        brake=active[:, 5] > 0,
        steady=active[:, 10] > 0,
        turn=active[:, 8] >= 20 / 45,
        settling=active[:, 16] > 0,
        cover=active[:, 19] > 0.3,
    )

    def pair(m):
        return cue[:, None] * m[:, [1, 5, 8, 10, 13, 16, 19]]

    # Smaller direction model has fewer nuisance variables than the
    # contact model and uses quarter-second movement at both clocks.
    item, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, i].T
    tiny = np.c_[
        np.ones(len(i)),
        i >= 5,
        t["step_now"],
        t["step_past"],
        t["own_steps"],
        hp / 100,
        h[r, -1, i, 6] / 100,
        weapon,
        t["blind"],
        item == 5,
        ammo.clip(0, 30) / 30,
        reload > 0,
        (ally_hp > 0).sum(1),
        abs(h[r, -1, i, 4]) / 45,
        before[:, [1, 7, 10, 12, 13, 18, 19]],
    ]

    def compact(z):
        return z[:, [1, 10, 5, 7, 12, 13, 16, 19]]

    fan = fans(d, t, mid[u, i], post[u, 1, i], past[u, 0, i])

    def transition(a, b):
        old = fan[:, a, 0]
        end = fan[:, b, 0]
        change = (end - old).clip(min=0)
        crossing = (old < 0.1) & (end >= 0.4)
        return np.c_[old, end, change, crossing, cue * change, cue * crossing, (end < 0.1) & (old >= 0.4)]

    blocks = dict(
        change=transition(0, 1),
        walk=transition(0, 2),
        swing=transition(0, 4),
        backwards=transition(5, 3),
        previous=transition(6, 0),
        old_fan=fan[:, 0],
        new_fan=fan[:, 1],
        old_yaw=fan[:, 2],
        back_fan=fan[:, 3],
        tiny=tiny,
        now=compact(active),
        other=compact(wrong),
        earlier=compact(before),
        base=base[:, forms["support"]],
        state=state,
        fire=fire,
        active=active,
        wrong=wrong,
        before=before,
        match=pair(active),
        mis=pair(wrong),
        prior=pair(before),
    )
    ids = {}
    n = 0
    for key, z in blocks.items():
        ids[key] = np.arange(n, n + z.shape[1])
        n += z.shape[1]

    def take(*keys):
        return np.concatenate([ids[k] for k in ("base", *keys)])

    core = ("state", "fire")
    plans = dict(
        frozen=take(),
        hp=take("state"),
        update=take(*core),
        motion=take("state", "active"),
        actual=take(*core, "active"),
        wrong=take(*core, "wrong"),
        lag=take(*core, "before"),
        pair=take(*core, "active", "match"),
        stale=take(*core, "active", "prior"),
        mis=take(*core, "active", "mis"),
    )
    for name, source in [("origin", "old_fan"), ("current", "new_fan"), ("fixed", "old_yaw"), ("reverse", "back_fan")]:
        plans[name] = np.r_[plans["actual"], ids[source]]
    lite = np.r_[ids["tiny"], ids["state"], ids["fire"]]
    small = dict(
        tiny=ids["tiny"],
        lite=lite,
        dynamic=np.r_[lite, ids["now"]],
        other=np.r_[lite, ids["other"]],
        earlier=np.r_[lite, ids["earlier"]],
        stable=np.r_[lite, ids["now"][:3]],
        turns=np.r_[lite, ids["now"][[3, 6]]],
        self_only=np.r_[ids["tiny"], ids["state"][:3], ids["fire"][:5], ids["fire"][-1]],
        team_only=np.r_[ids["tiny"], ids["state"][3:], ids["fire"][5:7]],
        hp_only=np.r_[ids["tiny"], ids["state"]],
        shots_only=np.r_[ids["tiny"], ids["fire"][[0, 1, 2, 3, 5, 6, 7, 8]]],
        guard=np.r_[lite, ids["now"][-1]],
    )
    for name, source in [("origin", "old_fan"), ("current", "new_fan"), ("fixed", "old_yaw"), ("reverse", "back_fan")]:
        small[name] = np.r_[small["dynamic"], ids[source]]
    for k in ("change", "walk", "swing", "backwards", "previous"):
        plans[k] = np.r_[plans["actual"], ids[k]]
        small[k] = np.r_[small["dynamic"], ids[k]]
    return np.column_stack(list(blocks.values())), (plans, small)


def main():
    d, h = development()[:2]
    hits, shots = events(d)
    post, _ = future(d, h)
    pre = np.flatnonzero(~h[:, -1, :, 13].any(1))
    past = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[pre, -5:-1:2][:, :, :, [0, 1, 2, 3, 5]]
    np.testing.assert_allclose(past[:, 0], h[pre, -2][:, :, [0, 1, 2, 3, 5]], atol=0.01)
    t, base, forms = design(d, h)
    r, i = t["r"], t["i"]
    q = t["quiet"]
    up = np.searchsorted(pre, r)
    live = post[up, 1, i, 4] > 0
    room = round_limits(d)[r] > 32
    death = np.load(OUT / "outcomes-local.npz")["when"][r, i]
    expected = (death == 0) | (death > 32)
    np.testing.assert_array_equal(live & room, expected & room)
    keep = q & room & live
    rows = []
    for scope, m in dict(quiet=q, cue=q & t["step_now"], fresh=q & t["fresh"]).items():
        rows.append(
            dict(
                score="eligibility",
                scope=scope,
                n=m.sum(),
                early_end=(m & ~room).sum(),
                early_death=(m & room & ~live).sum(),
                eligible=(m & keep).sum(),
            )
        )
    t = {k: v[keep] for k, v in t.items() if v.shape == keep.shape}
    x, plans = risk(d, h, pre, past, post, shots, t, base[keep], forms)
    del base
    assert np.isfinite(x).all()
    y = targets(t, hits)
    print("tasks", len(x), {k: v.sum() for k, v in y.items()}, flush=True)
    evaluate(d, t, x, plans, y, rows)
    pd.DataFrame(rows).to_csv(OUT / "reefview.csv", index=False, float_format="%.9g")


def alerts(d, t, y, activity, signed, rows):
    """Real-time selection, one per player-round and scope."""
    r = t["r"]
    pid = 10 * d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] + t["i"]
    order = np.argsort(d.seconds.to_numpy()[r], kind="stable")
    cue = t["step_now"]
    delta = signed["dynamic"]
    truth = y["first"].astype(float) - y["exposed"]
    kill = y["kill"].astype(float) - y["death"]
    for name, ok in dict(all=r >= 0, cue=cue, still=cue & t["still"], untouched=cue & t["isolated"]).items():
        hit = order[(ok & (activity >= 0.20))[order]]
        chosen = hit[np.unique(pid[hit], return_index=True)[1]]
        for label, mask in dict(
            all=delta >= -1, advantage=delta >= 0.2, danger=delta <= -0.2, neutral=abs(delta) < 0.2
        ).items():
            ix = chosen[mask[chosen]]
            if len(ix) < 30:
                continue
            ci = bootstrap(d, r[ix])
            rows.append(
                dict(
                    score="alert",
                    scope=name,
                    task=label,
                    n=len(ix),
                    rate=y["contact"][ix].mean(),
                    estimate=activity[ix].mean(),
                    first=y["first"][ix].sum(),
                    incoming=y["exposed"][ix].sum(),
                    delayed=t["late"][ix].sum(),
                    net_kill=kill[ix].mean(),
                    clean=y["clean"][ix].sum(),
                    expected=(activity[ix] * delta[ix]).mean(),
                    **ci(truth[ix]),
                )
            )


def decompose(d, t, x, plans, y, uncond, rows):
    """Held conditional direction scores applied to EVERY clock."""
    from coveview16 import identities

    r = t["r"]
    event = y["contact"]
    incoming = y["exposed"]
    outgoing = y["first"]
    assert np.array_equal(event, incoming | outgoing)
    methods = plans
    # identities penalizes intercept too. Center binary label on 0.5.
    p = identities(d, r, x, methods, outgoing.astype(float) - 0.5, event)
    signed = {k: (2 * z).clip(-1, 1) for k, z in p.items()}
    # Hold contact probability fixed unless explicitly varying the
    # contact component. Use training-only coefficients throughout.
    activity = uncond["actual"][:, 0]
    alerts(d, t, y, activity, signed, rows)
    scores = {k: activity * z for k, z in signed.items()}
    scores["flat"] = np.zeros_like(activity)
    scores["direct"] = uncond["actual"][:, 1] - uncond["actual"][:, 2]
    scores["base"] = uncond["update"][:, 1] - uncond["update"][:, 2]
    scores["no_motion"] = uncond["update"][:, 0] * signed["lite"]
    scores["no_action"] = uncond["frozen"][:, 0] * signed["tiny"]
    scores["cue_match"] = uncond["pair"][:, 0] * signed["dynamic"]
    scores["fan"] = uncond["current"][:, 0] * signed["current"]
    choices = [
        ("change", "dynamic"),
        ("change", "walk"),
        ("change", "swing"),
        ("change", "backwards"),
        ("change", "previous"),
        ("current", "dynamic"),
        ("current", "origin"),
        ("current", "fixed"),
        ("current", "reverse"),
        ("dynamic", "lite"),
        ("dynamic", "other"),
        ("dynamic", "earlier"),
        ("stable", "lite"),
        ("turns", "lite"),
        ("guard", "lite"),
        ("lite", "tiny"),
        ("lite", "hp_only"),
        ("lite", "shots_only"),
        ("lite", "team_only"),
        ("lite", "self_only"),
    ]
    for scope, keep in dict(
        quiet=r >= 0,
        cue=t["step_now"],
        still=t["step_now"] & t["still"],
        isolated=t["step_now"] & t["isolated"],
        no_cue=~t["step_now"],
    ).items():
        for conditional in [True, False]:
            m = keep & event if conditional else keep
            tests = (
                choices
                if conditional
                else choices
                + [
                    ("fan", "dynamic"),
                    ("fan", "direct"),
                    ("dynamic", "direct"),
                    ("dynamic", "base"),
                    ("dynamic", "no_motion"),
                    ("dynamic", "no_action"),
                    ("dynamic", "flat"),
                    ("lite", "direct"),
                    ("lite", "no_motion"),
                    ("cue_match", "dynamic"),
                ]
            )
            ci = bootstrap(d, r[m])
            for model, ref in tests:
                if scope not in ("quiet", "cue") and model not in ("dynamic", "fan", "current"):
                    continue
                if conditional:
                    a = (1 + signed[model][m]) / 2
                    b = (1 + signed[ref][m]) / 2
                    truth = outgoing[m]
                else:
                    a = scores[model][m]
                    b = scores[ref][m]
                    truth = outgoing[m].astype(float) - incoming[m]
                left = (truth - a) ** 2
                right = (truth - b) ** 2
                rows.append(
                    dict(
                        score="conditional" if conditional else "factored",
                        task="direction" if conditional else "net",
                        scope=scope,
                        n=m.sum(),
                        model=model,
                        ref=ref,
                        rate=truth.mean(),
                        estimate=a.mean(),
                        loss=left.mean(),
                        baseline=right.mean(),
                        **ci(right - left),
                    )
                )


def openings(d, t, answers, pred, rows):
    r = t["r"]
    cue = t["step_now"] & t["still"]
    for name, keep in dict(
        post=cue, isolated=t["step_now"] & t["isolated"], no_cue=~t["step_now"] & t["still"]
    ).items():
        for label, flag in dict(
            real=t["new_lane"],
            frozen_yaw=t["walk"],
            rotation=t["swing"],
            reverse=t["reverse"],
            previous=t["previous"],
            maintained=t["maintained"],
            opened_without_turn=t["new_lane"] & ~t["turn"],
            opened_turn=t["new_lane"] & t["turn"],
        ).items():
            m = keep & flag
            if m.sum() < 40:
                continue
            test = bootstrap(d, r[m])
            for k, key in enumerate(answers):
                if key not in ("contact", "net", "net_kill", "clean"):
                    continue
                if name != "post" and key == "net_kill":
                    continue
                z = answers[key][m]
                p = pred["actual"][m, k]
                rows.append(
                    dict(
                        score="opening",
                        scope=name,
                        task=key,
                        model=label,
                        n=m.sum(),
                        rate=z.mean(),
                        estimate=p.mean(),
                        expected=pred["change"][m, k].mean(),
                        first=answers["first"][m].sum(),
                        incoming=answers["exposed"][m].sum(),
                        **test(z - p),
                    )
                )


def evaluate(d, t, x, config, y, rows):
    plans, small = config
    r = t["r"]
    step = t["step_now"]
    still = t["still"]
    cohorts = dict(
        all=r >= 0,
        cue=step,
        fresh=t["fresh"],
        still=still & step,
        isolated=t["isolated"] & step,
        ready=step & still & t["ready"],
        peer=t["peer"] & step,
        fired=t["fired_new"] & step,
        no_cue=~step,
    )
    tests = [
        ("change", "actual"),
        ("change", "walk"),
        ("change", "swing"),
        ("change", "backwards"),
        ("change", "previous"),
        ("current", "actual"),
        ("current", "origin"),
        ("current", "fixed"),
        ("current", "reverse"),
        ("hp", "frozen"),
        ("update", "hp"),
        ("motion", "hp"),
        ("actual", "update"),
        ("actual", "wrong"),
        ("actual", "lag"),
        ("pair", "actual"),
        ("pair", "stale"),
        ("pair", "mis"),
    ]
    for cond in [False, True]:
        use = y["contact"] if cond else r >= 0
        answers = {"direction": y["first"][use]} if cond else y.copy()
        pred = fit(d, r[use], x[use], np.column_stack(list(answers.values())), plans)
        if not cond:
            decompose(d, t, x, small, y, pred, rows)
            for label, plus, minus in [("net", "first", "exposed"), ("net_kill", "kill", "death")]:
                answers[label] = y[plus].astype(float) - y[minus]
                a, b = list(y).index(plus), list(y).index(minus)
                for key, p in pred.items():
                    pred[key] = np.c_[p, p[:, a] - p[:, b]]
        if not cond:
            openings(d, t, answers, pred, rows)
        for scope, m in cohorts.items():
            mask = m[use]
            if mask.sum() < 80:
                continue
            ci = bootstrap(d, r[use][mask])
            for k, (key, ans) in enumerate(answers.items()):
                if scope not in ("all", "cue", "still") and key not in ("direction", "contact"):
                    continue
                z = ans[mask]
                for model, ref in tests:
                    if key not in ("contact", "direction", "net", "net_kill") and (model, ref) not in [
                        ("actual", "update"),
                        ("update", "hp"),
                    ]:
                        continue
                    if model in ("change", "current") and key not in ("contact", "net", "direction", "clean"):
                        continue
                    if scope not in ("all", "cue", "still") and model != "actual":
                        continue
                    a = pred[model][mask, k]
                    b = pred[ref][mask, k]
                    err = (a - z) ** 2
                    old = (b - z) ** 2
                    rows.append(
                        dict(
                            score="mse" if key.startswith("net") else "brier",
                            scope=scope,
                            task=key,
                            n=len(z),
                            model=model,
                            ref=ref,
                            rate=z.mean(),
                            estimate=a.mean(),
                            loss=err.mean(),
                            baseline=old.mean(),
                            **ci(old - err),
                        )
                    )
            if scope in ("cue", "still"):
                for action in ("brake", "turn", "steady", "settling", "cover", "fired_new", "new_lane", "open_lane"):
                    aa = t[action][use] & mask
                    bb = ~t[action][use] & mask
                    if min(aa.sum(), bb.sum()) < 30:
                        continue
                    for key in ["direction"] if cond else ["contact", "clean", "net", "net_kill"]:
                        z = answers[key]
                        j = list(answers).index(key)
                        before = pred["update"][:, j]
                        rows.append(
                            dict(
                                score="contrast",
                                task=key,
                                scope=scope,
                                model=action,
                                n=aa.sum(),
                                others=bb.sum(),
                                rate=z[aa].mean(),
                                other=z[bb].mean(),
                                estimate=before[aa].mean(),
                                expected=before[bb].mean(),
                            )
                        )


if __name__ == "__main__":
    main()
