"""A potential new engagement during a teammate's injury. Development only.

Every Yarn clock with estimated personal sight of at least one rival.
A living teammate j was hit 0..64 ticks ago. Player i was quiet for
32 ticks through impact, has yet to shoot, die or take opposing gun HP
through the clock. Do not require j or i to survive into the future.
First sample per episode and player is Fresh. Opened requires no sight
eight ticks earlier. Nearest crosshair rival selected using current
field of view, walls, flash, scope and smoke estimates. Personal models
assume friendly telemetry and potential views, never hidden rivals.
The yaw experiment is a separate sensitivity: estimated contact orientation
in coarse bins from demo yaw is not a screen measurement. Anonymous
step and shot cues are possible exposures, not confirmed hearing.

All outcomes run through +128 ticks or round end. Incoming and outgoing
are first personal firearm HP delays against any rival; threat, response
and assist restrict to that selected rival hitting i, i hitting the rival
and a teammate hitting the rival. Repeat is the rival hitting j. Missing
delays 999. Danger requires threat <=32 ticks. Safe is a response with
no incoming damage or death. Strike requires response <=64, beating
both incoming and assist. Window adds response >16. Slow changes the
response interval to 33..128, Clean also delays firing >16, Long uses
response >64 and fire >32. Help is response before Repeat and Incoming
when j lives at cutoff. Trade is responding with damage to j's killer
after j dies and before incoming. Neither requires the rival to die.
Back requires death to a living rival by firearm. Win is friendly side.

Lead uses compact logistic models. Notice requires first personal gun
damage involving that selected rival in either direction 17..128 ticks
ahead and own fire delayed >8 ticks. Warning uses 33..128 and >16.
Ties can count. Factor predicts the chance of no early HP or personal
fire times the conditional contact chance, filtering only in training.
Late is any first incoming at 33..128. Proxy adds demo facing to Lead.

Base ridge has current personal aim geometry, sight history, equipment,
movement, friendly and public context. P adds tracking, friendly sight
and estimated anonymous cues. Only sensitivity models use rival yaw:
Facing = within 30 or 60 degrees horizontally or beyond 120; Stale uses
eight ticks earlier where also visible, otherwise current. Other uses
a cyclic living ally's bearing with self fallback. Binned rounds to 90
degree world axes. Broad is a 60-degree threshold. Joint adds facing
toward the injured ally and interactions. Series intervals condition
on fitted predictions. Hold out teams, map and tournament.

Role models forecast who this visible rival will hit first if j still
lives. Class 0 neither or tied, 1 helper i, 2 victim j. Earlier hits
become 0 for delayed forecasts. Ref adds each player's distance and angle
between their bearings at the marker. Body adds yaw within 30 degrees
of each bearing. Swap exchanges assignment only at test. Travel uses
a tracked contact's observed two-point displacement along and across
both bearings. Reflected reverses the world Y component. Scores are
nonnegative ridge predictions normalized to one; Brier sums classes.
Parts splits that loss exactly into occurrence and signed recipient
error. Correct is conditional on a unique recipient; rules and threshold
alerts count no contact as misses. Rule B counts ties and no contacts,
with direction called only when exactly one player is within 30 degrees.

Positive gains favor model over reference. All alerts take first crossing
per round and highest score at ties. A successes, B average forecast,
gain observed minus forecast. Half and Second count hits after 32 and 64
ticks. Lead is median seconds on success; Quiet requires first own shot
after 16 ticks. Associations unadjusted. Residuals subtract P. All are
exploratory. No claims about causality, intention or actual perception.
"""

import numpy as np
import pandas as pd
from arborview16 import contrast
from bayview16 import fit
from cedarview16 import events, first
from history16 import OUT, development
from refugegrid16 import read
from rotateroute16 import bootstrap
from zephyrview16 import AGES, angle, eye, gaze, geometry, masks, torso


def load(d, z):
    with np.load(OUT / "yarnview-local.npz") as f:
        row = np.flatnonzero(f["seen"])
        t = {
            key: f[key][row]
            for key in (
                "r",
                "i",
                "j",
                "age",
                "e",
                "tick",
                "clock",
                "steps",
                "loud",
                "ally_live",
                "health",
                "ally_hp",
                "opened",
                "seen",
                "prev_seen",
                "ready",
                "ally_shots",
                "peer_shots",
                "speed",
                "turn",
                "stopped",
                "duration",
                "ally_seen",
                "gap",
                "step32",
                "loud32",
            )
        }
        t["row"] = row
        lags = {key: f[key][row] for key in ("lag", "outgoing", "fire", "death")}
    with np.load(OUT / "zephyrview-local.npz") as f:
        for key in ("e", "i", "j", "r", "age"):
            np.testing.assert_array_equal(f[key][row], t[key])
        h = f["x"][row]
    e, i, j, age = t["e"], t["i"], t["j"], t["age"]
    a = np.arange(len(e))
    assert (t["clock"] == t["tick"] + age).all()
    idx = np.unique(e * 10 + i, return_index=True)[1]
    fresh = np.zeros(len(i), bool)
    fresh[idx] = True
    assert (np.diff(age) >= 0).all()
    t["fresh"] = fresh
    ep, v = masks(d, z)
    ix = np.searchsorted(ep, e)
    n = np.searchsorted(AGES, age)
    np.testing.assert_array_equal(ep[ix], e)
    current = v[n, ix, i]
    front, chosen, pose = geometry(z, e, i, n, current)
    assert (chosen >= 0).all()
    np.testing.assert_allclose(front, h[:, :14], atol=1e-6)
    track = v[n - 1, ix, i, chosen]
    np.testing.assert_array_equal(track, h[:, 22] > 0)
    now = z["x"][e, z["off"].searchsorted(age)]
    past = z["x"][e, z["off"].searchsorted(age - 8)]
    marker = torso(now[a, chosen])
    delta = marker - eye(pose)
    err = angle(gaze(pose), delta)
    dist = np.linalg.norm(delta, axis=1)
    friend = np.arange(10) // 5 == i[:, None] // 5
    alive = now[:, :, 5] > 0
    peers = friend & alive & (np.arange(10) != i[:, None])
    shared = v[n, ix, :, chosen] & peers
    face = gaze(now.reshape(-1, 15))
    point = marker[:, None, :] - eye(now.reshape(-1, 15)).reshape(len(i), 10, 3)
    aim = angle(face, point.reshape(-1, 3)).reshape(len(i), 10)
    closest = np.where(shared, aim, np.inf).argmin(1)
    coverer = np.where(shared.any(1), closest, -1)
    aligned = (shared & (aim <= 10)).any(1)
    source = gaze(past[a, i])
    change = angle(source, delta) - err
    previous = eye(past[a, i])
    move = angle(gaze(pose), marker - previous) - err
    turn = angle(source, gaze(pose))
    velocity = np.linalg.norm(eye(pose)[:, :2] - previous[:, :2], axis=1) * 8
    t.update(
        marker=marker,
        angle=err,
        range=dist,
        track=track,
        shared=shared.any(1),
        coverer=coverer,
        aligned=aligned,
        ally_shared=shared[a, j],
        allies=peers.sum(1) + 1,
        foes=(~friend & alive).sum(1),
        rotation=turn,
        velocity=velocity,
        aim_gain=change,
        move_gain=move,
    )
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        np.testing.assert_array_equal(ep, f["ep"])
        sound = f["sound"]
        shot = f["shots"]
    q = n + 1
    recent = sound[ix, i, :, q]
    np.testing.assert_array_equal(recent[:, 0], t["steps"])
    np.testing.assert_array_equal(recent[:, 1], t["loud"])
    assert (shot[ix, i, q] == 0).all()
    allyfire = shot[ix, :, q] > 0
    target_fire = (shared & allyfire).any(1)
    t["shared_shot"] = target_fire
    crew = np.c_[
        shared.sum(1),
        t["shared"],
        t["ally_shared"],
        aligned,
        (np.exp(-aim / 12) * shared).max(1),
        target_fire,
        (shared & allyfire & (aim < 10)).any(1),
        (v[n, ix].any(2) & peers).sum(1),
    ]
    rotate = (np.arange(10) - i[:, None] - 1) % 10
    alt = np.where(peers.any(1), np.where(peers, rotate, 11).argmin(1), i)
    basic = np.c_[
        np.ones(len(i)),
        i < 5,
        age / 64,
        age == 0,
        t["allies"],
        t["foes"],
        t["ally_live"],
        t["health"] / 100,
        t["ally_hp"] / 100,
        np.exp(-t["gap"] / 700),
        t["ready"],
        pose[:, 6:9] / [100, 5000, 30],
        pose[:, 9:12],
        t["opened"],
        t["duration"] / 8,
        t["ally_seen"],
        t["ally_shots"],
        t["peer_shots"],
        velocity / 220,
        t["stopped"],
        turn.clip(max=90) / 90,
        (t["clock"] - z["start"][e]) / 6400,
        front,
    ]
    audio = np.c_[recent, t["step32"], t["loud32"]]
    last = sound[ix, i, :, q - 1]
    wrong = sound[ix, alt, :, q]
    own = np.c_[h[:, 14:36], h[:, 44:], change.clip(-45, 45) / 45, move.clip(-30, 30) / 30, turn < 4, change > 4]
    t.update(hearing_peer=alt)
    return t, lags, chosen, basic, own, crew, audio, last, wrong, now, past, alt


def labels(d, z, t, lags, chosen):
    ev, fall, killer, gun = events(d, z)
    r, i, j, clock = t["r"], t["i"], t["j"], t["clock"]
    log = ev[
        (ev[:, 5] == 0)
        & (ev[:, 4] == 1)
        & (ev[:, 6] > 0)
        & (ev[:, 2] >= 0)
        & (ev[:, 3] >= 0)
        & (ev[:, 2] // 5 != ev[:, 3] // 5)
    ]
    left, right = np.searchsorted(log[:, 0], [r, r + 1])
    n = right - left
    a = np.repeat(np.arange(len(i)), n)
    records = log[np.repeat(left - n.cumsum() + n, n) + np.arange(len(a))]
    tick = records[:, 1] - clock[a]
    who, recipient = records[:, 2:4].T

    def lag(flag):
        result = np.full(len(i), 999)
        keep = flag & (tick > 0) & (tick <= 128)
        np.minimum.at(result, a[keep], tick[keep])
        return result

    me = i[a]
    rival = chosen[a]
    response = lag((who == me) & (recipient == rival))
    incoming = lag(recipient == me)
    outgoing = lag(who == me)
    threat = lag((who == rival) & (recipient == me))
    repeat = lag((who == rival) & (recipient == j[a]))
    assist = lag((who != me) & (who // 5 == me // 5) & (recipient == rival))
    cover = lag((who == t["coverer"][a]) & (recipient == rival))

    def delay(name):
        val = lags[name] - t["age"]
        assert (val > 0).all()
        return np.where(val <= 128, val, 999)

    np.testing.assert_array_equal(delay("lag"), incoming)
    np.testing.assert_array_equal(delay("outgoing"), outgoing)
    lost = delay("death")
    fire = delay("fire")
    when = fall[r, i]
    assert (when > clock).all()
    np.testing.assert_array_equal(lost, np.where(when - clock <= 128, when - clock, 999))
    src = killer[r, i]
    back = (lost <= 128) & (src >= 0) & (src // 5 != i // 5) & gun[r, i] & (fall[r, src] > when)
    t.update(
        incoming=incoming,
        outgoing=outgoing,
        threat=threat,
        response=response,
        assist=assist,
        cover=cover,
        repeat=repeat,
        exit=lost,
        fire=fire,
    )
    hit = incoming <= 128
    strike = (response <= 64) & (response < incoming) & (response < assist)
    return dict(
        hit=hit,
        early=incoming <= 32,
        late=hit & (incoming > 32),
        back=back,
        win=d.win.to_numpy()[r] == (i < 5),
        danger=threat <= 32,
        same_hit=threat <= 128,
        own_hit=response <= 128,
        ally_hit=assist <= 128,
        give=response <= 32,
        strike=strike,
        window=strike & (response > 16),
        first_shot=(fire < incoming) & (fire < lost),
        slow=(response > 32) & (response <= 128) & (response < incoming) & (response < assist),
        clean=(response > 32) & (response <= 128) & (response < incoming) & (response < assist) & (fire > 16),
        long=(response > 64) & (response <= 128) & (response < incoming) & (response < assist) & (fire > 32),
        help=(response <= 128) & (response < incoming) & t["ally_live"] & (response < repeat),
        repeated=repeat <= 128,
        trade=(response < incoming) & (response <= 128) & (response + clock > fall[r, j]) & (chosen == killer[r, j]),
        safe=(response <= 128) & ~hit & (lost > 128),
    )


def facing(t, now, past, chosen, alt):
    # The demo's aiming yaw is not a measured on-screen pose.
    # Keep coarse facing variants separate from the player models.
    a = np.arange(len(chosen))
    foe = now[a, chosen]
    i, j = t["i"], t["j"]
    yaw = foe[:, 3]

    def target(loc, heading):
        diff = loc[:, :2] - foe[:, :2]
        orient = np.degrees(np.arctan2(diff[:, 1], diff[:, 0]))
        e = np.abs((heading - orient + 180) % 360 - 180)
        return np.c_[e <= 30, e <= 60, e > 120]

    current = target(now[a, i], yaw)
    old = yaw.copy()
    k = np.flatnonzero(t["track"])
    old[k] = past[k, chosen[k], 3]
    earlier = target(now[a, i], old)
    ally = target(now[a, j], yaw) & t["ally_live"][:, None]
    peer = target(now[a, alt], yaw)
    t.update(
        frontal=current[:, 0], toward=current[:, 1], prior_frontal=earlier[:, 0] & t["track"], ally_frontal=ally[:, 0]
    )
    return dict(
        facing=current,
        broad=current[:, 1:2],
        stale=earlier,
        other=peer,
        rotated=target(now[a, i], yaw + 90),
        binned=target(now[a, i], np.rint(yaw / 90) * 90),
        joint=np.c_[current, ally, current[:, 0] & t["aligned"], current[:, 0] & t["loud"], current[:, 0] & t["steps"]],
    )


def models(t, basic, own, crew, audio, last, wrong, orientation):
    # Current personal geometry, shared and own history. Deliberately
    # keep all estimates of rival facing out of the main player path.
    mats = [basic]
    forms = {"base": np.arange(basic.shape[1])}

    def add(key, parent, x):
        q = sum(block.shape[1] for block in mats)
        mats.append(x)
        forms[key] = np.r_[forms[parent], q : q + x.shape[1]]

    add("motion", "base", own)
    add("team", "motion", crew)
    add("p", "team", audio)
    add("silent", "team", audio[:, 2:])
    add("pulse", "team", audio[:, :2])
    add("earlier", "team", last)
    add("swap", "team", wrong)
    add("direct", "base", np.c_[crew, audio])
    add("without", "motion", audio)
    for key, block in orientation.items():
        add(key, "p", block)
    add("change", "facing", orientation["stale"])
    add("ally", "facing", np.c_[t["ally_frontal"], t["ally_frontal"] & ~t["frontal"]])
    return np.column_stack(mats), forms


def lead(d, t, y, p, rows):
    from exactbridge16 import partners
    from scipy.special import expit

    r = t["r"]
    exchange = np.minimum(t["incoming"], t["outgoing"])
    pair = (exchange <= 128) & (exchange == np.minimum(t["response"], t["threat"]))
    active = exchange > 32
    waiting = active & (t["fire"] > 16)
    notice = pair & (exchange > 16) & (t["fire"] > 8)
    warning = pair & waiting
    alone = pair & (exchange == t["response"]) & (t["incoming"] > exchange)
    t.update(exchange=exchange, pair=pair, notice=notice, warning=warning, initiator=alone)
    names = dict(
        notice=notice,
        warning=warning,
        window=y["window"],
        danger=y["danger"],
        safe=y["safe"],
        slow=y["slow"],
        late=y["late"],
    )
    prior = np.c_[
        np.ones(len(r)),
        np.exp(-t["angle"] / 5),
        np.exp(-t["angle"] / 20),
        t["range"] / 1200,
        t["opened"],
        t["fresh"],
        t["age"] / 64,
        t["track"],
        t["ready"],
        t["ally_live"],
        t["health"] / 100,
        t["allies"] / 5,
        t["velocity"] / 200,
        t["steps"],
        t["loud"],
        t["rotation"].clip(max=50) / 50,
        t["aim_gain"].clip(-40, 40) / 40,
        t["shared"],
        t["shared_shot"],
        t["aligned"],
        t["stopped"],
    ]
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, code = np.unique(group, return_index=True, return_inverse=True)
    splits = list(partners(d, r[ix], 0, "both", True))
    estimates = {}
    for key, x in [("lead", prior), ("proxy", np.c_[prior, t["frontal"], t["toward"], t["ally_frontal"]])]:
        reg = np.eye(x.shape[1]) * 6
        reg[0, 0] = 0

        def fit_binary(truth, qualified, x=x, reg=reg):
            scores = np.zeros(len(r))
            for tr, te in splits:
                idx = tr[code] & qualified
                a = x[idx]
                b = truth[idx]
                w = np.zeros(x.shape[1])
                for _ in range(10):
                    q = expit(a @ w)
                    step = np.linalg.solve((a.T * (q * (1 - q))) @ a + reg, a.T @ (q - b) + reg @ w)
                    w -= step
                    if np.linalg.norm(step) < 1e-8:
                        break
                scores[te[code]] = expit(x[te[code]] @ w)
            return scores

        scores = {name: fit_binary(truth, t["seen"]) for name, truth in names.items()}
        scores["factor"] = fit_binary(waiting, t["seen"]) * fit_binary(pair, waiting)
        estimates[key] = scores
        t.update({key + "_" + name: val for name, val in scores.items()})

    once = np.zeros(len(r), bool)
    once[first(r, t["clock"], -t["angle"])] = True
    for scope, m in dict(all=t["seen"], fresh=t["fresh"], opened=t["opened"], round=once).items():
        k = np.flatnonzero(m)
        boot = bootstrap(d, r[k])
        for label, truth in names.items():
            checks = [("proxy", "lead", estimates["proxy"][label], estimates["lead"][label])]
            if label in y:
                checks.extend(
                    [
                        ("lead", "p", estimates["lead"][label], p["p"][label]),
                        ("proxy", "facing", estimates["proxy"][label], p["facing"][label]),
                    ]
                )
            if label == "warning":
                for key in ("lead", "proxy"):
                    checks.append((key + "_factor", key, estimates[key]["factor"], estimates[key][label]))
            for model, ref, one, two in checks:
                a = (one[k] - truth[k]) ** 2
                b = (two[k] - truth[k]) ** 2
                rows.append(
                    dict(
                        test="compact",
                        scope=scope,
                        label=label,
                        model=model,
                        ref=ref,
                        n=len(k),
                        rate=truth[k].mean(),
                        a=a.mean(),
                        b=b.mean(),
                        **boot(b - a),
                    )
                )

    for name, lag, cuts in [
        ("notice", "exchange", [0.35, 0.5]),
        ("warning", "exchange", [0.20, 0.30]),
        ("window", "response", [0.20, 0.30]),
        ("slow", "response", [0.15]),
        ("late", "incoming", [0.25]),
        ("safe", "response", [0.4, 0.55]),
        ("danger", "threat", [0.4]),
    ]:
        truth = names[name]
        options = {k: val[name] for k, val in estimates.items()}
        if name == "warning":
            options.update({k + "_factor": val["factor"] for k, val in estimates.items()})
        for model, pred in options.items():
            for cut in cuts:
                q = np.flatnonzero(pred >= cut)
                if len(q) < 10:
                    continue
                k = q[first(r[q], t["clock"][q], pred[q])]
                success = truth[k]
                dt = t[lag][k][success]
                rows.append(
                    dict(
                        test="alert",
                        scope=str(cut),
                        label=name,
                        model=model,
                        n=len(k),
                        a=success.sum(),
                        b=pred[k].mean(),
                        rate=success.mean(),
                        lead=np.median(dt) / 64 if len(dt) else np.nan,
                        half=(dt > 32).sum(),
                        second=(dt > 64).sum(),
                        quiet=(success & (t["fire"][k] > 16)).sum(),
                        **bootstrap(d, r[k])(success - pred[k]),
                    )
                )


def roles(d, t, chosen, now, past, basic, crew, rows):
    # Three-way outcome for all choices with ally still alive at pause.
    # Separate demo-facing audit. Do not point to an unseen player.
    k = np.flatnonzero(t["ally_live"])
    i, j = t["i"][k], t["j"][k]
    r = t["r"][k]
    n = len(k)
    loc = now[k, chosen[k], :2]

    def axis(slot):
        delta = now[k, slot, :2] - loc
        return np.degrees(np.arctan2(delta[:, 1], delta[:, 0])), np.linalg.norm(delta, axis=1)

    ai, di = axis(i)
    aj, dj = axis(j)

    def gap(x, y):
        return np.abs((x - y + 180) % 360 - 180)

    separation = gap(ai, aj)
    yaw = now[k, chosen[k], 3]
    prior = yaw.copy()
    track = t["track"][k]
    old = k[track]
    prior[track] = past[old, chosen[old], 3]

    def signs(w, threshold=30):
        f = gap(ai, w) <= threshold
        a = gap(aj, w) <= threshold
        return np.c_[f, a, f & ~a, a & ~f]

    body = signs(yaw)
    np.testing.assert_array_equal(body[:, 0], t["frontal"][k])
    np.testing.assert_array_equal(body[:, 1], t["ally_frontal"][k])
    # Swap the orientation signal; use the same slopes in the held data
    # for this test only. Refitting swapped columns would just relabel.
    core = np.c_[
        basic[k],
        crew[k],
        di / 1200,
        dj / 1200,
        np.exp(-di / 600),
        np.exp(-dj / 600),
        separation / 90,
        separation > 30,
        t["loud"][k],
        t["steps"][k],
        t["step32"][k],
        t["loud32"][k],
    ]
    alternatives = dict(
        body=body,
        broad=signs(yaw, 60),
        binned=signs(np.rint(yaw / 90) * 90),
        stale=signs(prior),
        rotated=signs(yaw + 90),
    )
    # Does the visible two-point travel axis substitute for body yaw?
    # Only measured when this same actor could be seen twice. Compare
    # approach along each bearing and a reflected-motion control.
    travel = np.zeros_like(loc)
    travel[track] = loc[track] - past[old, chosen[old], :2]
    speed = np.linalg.norm(travel, axis=1)

    def velocity(vec):
        def toward(bearing):
            theta = np.deg2rad(bearing)
            direction = np.c_[np.cos(theta), np.sin(theta)]
            forward = (vec * direction).sum(1)
            side = np.abs((vec * direction[:, ::-1] * [1, -1]).sum(1))
            return np.c_[forward / 32, side / 32, forward > 5, forward < -5]

        return np.c_[track, speed / 32, toward(ai), toward(aj)]

    alternatives.update(travel=velocity(travel), reflected=velocity(travel * [1, -1]))
    a, b = t["threat"][k], t["repeat"][k]
    y = np.where(a < b, 1, np.where(a > b, 2, 0))
    labels = np.eye(3)[y]
    # The earlier hits stay in the test set as class zero (too soon).
    delayed = {w: np.eye(3)[np.where(np.minimum(a, b) > w, y, 0)] for w in (16, 32, 64)}
    response = np.column_stack([labels, *delayed.values()])
    t["role"] = np.full(len(t["r"]), -1)
    t["role"][k] = y
    t["role_lag"] = np.full(len(t["r"]), 999)
    t["role_lag"][k] = np.where(y == 0, 999, np.minimum(a, b))
    t["separation"] = np.zeros(len(t["r"]))
    t["separation"][k] = separation
    from exactbridge16 import partners

    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, code = np.unique(group, return_index=True, return_inverse=True)
    splits = list(partners(d, r[ix], 0, "both", True))
    estimates = {}
    for key, extra in dict(ref=np.empty((n, 0)), **alternatives).items():
        mat = np.c_[core, extra]
        score = np.zeros_like(response)
        swap = np.zeros_like(score)
        penalty = 20 * np.eye(mat.shape[1])
        penalty[0, 0] = 0
        for tr, te in splits:
            block = mat[tr[code]]
            coef = np.linalg.solve(block.T @ block + penalty, block.T @ response[tr[code]])
            use = te[code]
            score[use] = mat[use] @ coef
            if key == "body":
                swap[use] = np.c_[core[use], body[use][:, [1, 0, 3, 2]]] @ coef
        estimates[key] = score
        if key == "body":
            estimates["swap"] = swap
    timing = {w: {} for w in delayed}
    for name, raw in estimates.items():
        cube = raw.clip(min=0).reshape(len(k), 4, 3)
        cube /= cube.sum(2, keepdims=True)
        scores = cube[:, 0]
        for h, w in enumerate(delayed, 1):
            timing[w][name] = cube[:, h]
            if name in ("body", "ref"):
                t[f"delay{w}_{name}"] = np.zeros((len(t["r"]), 3))
                t[f"delay{w}_{name}"][k] = cube[:, h]
        estimates[name] = scores
        t["role_" + name] = np.zeros((len(t["r"]), 3))
        t["role_" + name][k] = scores
    discord = body[:, 2:].any(1)
    once = np.zeros(n, bool)
    once[first(r, t["clock"][k], -t["angle"][k])] = True
    for scope, mask in dict(
        all=np.ones(n, bool),
        first=once,
        discord=discord,
        wide=separation > 45,
        new=t["opened"][k],
        track=track,
        shared=t["ally_shared"][k],
        central=(t["range"][k] <= 1200) & (t["angle"][k] <= 20),
        moved=track & (speed > 5),
        trigger=(t["age"][k] == 0),
    ).items():
        ix = np.flatnonzero(mask)
        boot = bootstrap(d, r[ix])
        for name, ref in [
            ("body", "ref"),
            ("travel", "ref"),
            ("travel", "reflected"),
            ("body", "travel"),
            ("body", "swap"),
            ("body", "stale"),
            ("body", "rotated"),
            ("binned", "ref"),
            ("broad", "ref"),
        ]:
            left = estimates[name][ix]
            right = estimates[ref][ix]
            error = ((left - labels[ix]) ** 2).sum(1)
            base = ((right - labels[ix]) ** 2).sum(1)
            rows.append(
                dict(
                    test="role",
                    label="brier",
                    scope=scope,
                    model=name,
                    ref=ref,
                    n=len(ix),
                    a=error.mean(),
                    b=base.mean(),
                    **boot(base - error),
                )
            )
        if scope in ("all", "first", "discord", "new", "track"):
            for threshold in (0, 16, 32, 64):
                truth = labels[ix] if threshold == 0 else delayed[threshold][ix]
                posted = estimates if threshold == 0 else timing[threshold]

                def parts(raw, target=truth):
                    residual = raw - target
                    occurrence = 1.5 * residual[:, 0] ** 2
                    direction = 0.5 * (residual[:, 1] - residual[:, 2]) ** 2
                    total = occurrence + direction
                    np.testing.assert_allclose(total, (residual**2).sum(1), atol=1e-7)
                    return dict(frequency=occurrence, direction=direction, total=total)

                a0 = parts(posted["body"][ix])
                b0 = parts(posted["ref"][ix])
                for metric, loss in a0.items():
                    naive = b0[metric]
                    rows.append(
                        dict(
                            test="parts",
                            label=metric,
                            scope=scope,
                            model=str(threshold),
                            n=len(ix),
                            rate=1 - truth[:, 0].mean(),
                            a=loss.mean(),
                            b=naive.mean(),
                            **boot(naive - loss),
                        )
                    )
        for name, score in estimates.items():
            active = ix[y[ix] > 0]
            recipient = 1 + score[active, 1:].argmax(1)
            correct = recipient == y[active]
            rows.append(
                dict(
                    test="role",
                    label="correct",
                    scope=scope,
                    model=name,
                    n=len(active),
                    a=correct.sum(),
                    rate=correct.mean(),
                    **bootstrap(d, r[active])(correct.astype(float)),
                )
            )
    for scope, mask, label in [("helper", body[:, 2], 1), ("victim", body[:, 3], 2), ("distinct", discord, 0)]:
        q = np.flatnonzero(mask)
        for choice, idx in [("all", q), ("round", q[first(r[q], t["clock"][k[q]], -t["angle"][k[q]])])]:
            called = np.where(body[idx, 2], 1, 2)
            if label:
                assert (called == label).all()
            correct = y[idx] == called
            lag = t["role_lag"][k[idx]][correct]
            rows.append(
                dict(
                    test="rule",
                    scope=scope,
                    model=choice,
                    label="correct",
                    n=len(idx),
                    a=correct.sum(),
                    b=(y[idx] == 0).sum(),
                    rate=correct.mean(),
                    lead=np.median(lag) / 64,
                    half=(lag > 32).sum(),
                    second=(lag > 64).sum(),
                    **bootstrap(d, r[idx])(correct.astype(float)),
                )
            )
    for name in ("body", "ref", "broad"):
        score = estimates[name]
        confidence = score[:, 1:].max(1)
        for cut in (0.40, 0.55):
            pool = np.flatnonzero(confidence >= cut)
            if len(pool) < 12:
                continue
            ix = pool[first(r[pool], t["clock"][k[pool]], confidence[pool])]
            call = 1 + score[ix, 1:].argmax(1)
            truth = y[ix] == call
            lag = t["role_lag"][k[ix]][truth]
            rows.append(
                dict(
                    test="role_alert",
                    scope=str(cut),
                    model=name,
                    label="correct",
                    n=len(ix),
                    a=truth.sum(),
                    b=confidence[ix].mean(),
                    rate=truth.mean(),
                    lead=np.median(lag) / 64,
                    half=(lag > 32).sum(),
                    second=(lag > 64).sum(),
                    **bootstrap(d, r[ix])(truth - confidence[ix]),
                )
            )

    for dt, posts in timing.items():
        for model in ("body", "ref"):
            score = posts[model]
            confidence = score[:, 1:].max(1)
            cut = {16: 0.25, 32: 0.15, 64: 0.08}[dt]
            q = np.flatnonzero(confidence >= cut)
            ix = q[first(r[q], t["clock"][k[q]], confidence[q])]
            call = score[ix, 1:].argmax(1) + 1
            success = delayed[dt][ix, call].astype(bool)
            lag = t["role_lag"][k[ix]][success]
            rows.append(
                dict(
                    test="delay_alert",
                    label=str(dt),
                    scope=str(cut),
                    model=model,
                    n=len(ix),
                    a=success.sum(),
                    b=confidence[ix].mean(),
                    rate=success.mean(),
                    lead=np.median(lag) / 64 if len(lag) else np.nan,
                    half=(lag > 32).sum(),
                    second=(lag > 64).sum(),
                    **bootstrap(d, r[ix])(success - confidence[ix]),
                )
            )


def solve(rows):
    d = development()[0]
    z = read()
    t, lags, chosen, basic, own, crew, audio, last, wrong, now, past, alt = load(d, z)
    orientation = facing(t, now, past, chosen, alt)
    x, forms = models(t, basic, own, crew, audio, last, wrong, orientation)
    assert np.isfinite(x).all()
    y = labels(d, z, t, lags, chosen)
    t.update(y)
    raw = fit(d, t["r"], x, np.column_stack(list(y.values())), forms)
    pred = {key: dict(zip(y, m.T, strict=True)) for key, m in raw.items()}
    for key in ("base", "p", "facing", "broad", "stale", "joint"):
        t.update({key + "_" + label: val for label, val in pred[key].items()})
    lead(d, t, y, pred, rows)
    roles(d, t, chosen, now, past, basic, crew, rows)
    np.savez_compressed(OUT / "mapleview-local.npz", **t)
    return d, t, y, pred


def scores(d, t, y, p, rows):
    r = t["r"]
    once = np.zeros(len(r), bool)
    once[first(r, t["clock"], -t["angle"])] = True
    groups = dict(
        all=t["seen"],
        fresh=t["fresh"],
        opened=t["opened"],
        track=t["track"],
        round=once,
        switch=~t["track"] & ~t["opened"],
        shared=t["shared"],
        solo=~t["shared"],
        ready=t["ready"],
        no_gun=~t["loud"],
        central=(t["angle"] <= 20) & (t["range"] < 1250),
        multi=t["hearing_peer"] != t["i"],
    )
    for scope, use in groups.items():
        if use.sum() < 12:
            continue
        k = np.flatnonzero(use)
        boot = bootstrap(d, r[k])
        pairs = [("p", "base"), ("facing", "p"), ("broad", "p")]
        if scope in ("all", "track", "fresh", "opened", "multi"):
            pairs.extend(
                [
                    ("facing", "other"),
                    ("facing", "stale"),
                    ("facing", "rotated"),
                    ("binned", "p"),
                    ("joint", "facing"),
                    ("p", "team"),
                    ("p", "without"),
                    ("p", "direct"),
                ]
            )
        if scope == "all":
            pairs.extend(
                [
                    ("motion", "base"),
                    ("team", "motion"),
                    ("pulse", "earlier"),
                    ("pulse", "swap"),
                    ("change", "stale"),
                    ("ally", "facing"),
                ]
            )
        for model, ref in pairs:
            names = list(y) if scope == "all" else ("danger", "window", "slow", "back", "win", "safe")
            for label in names:
                target = y[label][k]
                a = (p[model][label][k] - target) ** 2
                b = (p[ref][label][k] - target) ** 2
                rows.append(
                    dict(
                        test="score",
                        scope=scope,
                        label=label,
                        model=model,
                        ref=ref,
                        n=len(k),
                        rate=target.mean(),
                        a=a.mean(),
                        b=b.mean(),
                        **boot(b - a),
                    )
                )


def alerts(d, t, y, p, rows):
    r = t["r"]
    for label, lag, thresholds in [
        ("window", "response", [0.25, 0.4]),
        ("strike", "response", [0.5]),
        ("slow", "response", [0.15, 0.25]),
        ("clean", "response", [0.15]),
        ("long", "response", [0.08]),
        ("danger", "threat", [0.40, 0.55]),
        ("hit", "incoming", [0.5]),
        ("late", "incoming", [0.3]),
        ("back", "exit", [0.4]),
        ("safe", "response", [0.4]),
        ("ally_hit", "assist", [0.4]),
    ]:
        for model in ("base", "p", "facing", "broad"):
            pred = p[model][label]
            for threshold in thresholds:
                q = np.flatnonzero(pred >= threshold)
                if len(q) < 10:
                    continue
                k = q[first(r[q], t["clock"][q], pred[q])]
                success = y[label][k]
                delays = t[lag][k][success]
                rows.append(
                    dict(
                        test="alert",
                        scope=str(threshold),
                        label=label,
                        model=model,
                        n=len(k),
                        a=success.sum(),
                        b=pred[k].mean(),
                        rate=success.mean(),
                        lead=np.median(delays) / 64 if len(delays) else np.nan,
                        half=(delays > 32).sum(),
                        second=(delays > 64).sum(),
                        quiet=(success & (t["fire"][k] > 16)).sum(),
                        **bootstrap(d, r[k])(success - pred[k]),
                    )
                )


def compare(d, t, y, p, rows):
    r = t["r"]
    for key, flag, scope in [
        ("side", ~t["frontal"], t["seen"]),
        ("opening", ~t["frontal"], t["opened"]),
        ("fresh", ~t["frontal"], t["fresh"]),
        ("track", ~t["frontal"], t["track"]),
        ("pivot", t["frontal"], t["track"] & ~t["prior_frontal"]),
        ("ally", t["ally_frontal"], t["ally_live"] & ~t["frontal"]),
        ("aligned", t["aligned"], t["seen"]),
        ("shared", t["shared"], t["seen"]),
        ("ally_shared", t["ally_shared"], t["ally_live"]),
        ("aim_gain", t["aim_gain"] > 5, t["track"]),
        ("step", t["steps"], t["seen"]),
        ("gun", t["loud"], t["seen"]),
    ]:
        k = np.flatnonzero(scope)
        if min(flag[k].sum(), (~flag[k]).sum()) < 12:
            continue
        stat = contrast(d, r[k], flag[k])
        for name in (
            "danger",
            "same_hit",
            "window",
            "strike",
            "slow",
            "own_hit",
            "ally_hit",
            "back",
            "trade",
            "win",
            "safe",
        ):
            obs = y[name][k]
            rows.append(dict(test="association", scope=key, label=name, **stat(obs)))
            if name in ("window", "danger", "safe", "win"):
                rows.append(dict(test="residual", scope=key, label=name, **stat(obs - p["p"][name][k])))


def main():
    rows = []
    d, t, y, p = solve(rows)
    scores(d, t, y, p, rows)
    alerts(d, t, y, p, rows)
    compare(d, t, y, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "mapleview.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
