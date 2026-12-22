"""Elderberry. Anticipating which surviving teammates will turn after a kill.

Development only. Every active Dahlia opposing gun kill is an opportunity
for every living player except the killer. Keep simultaneous kills and
short rounds. A rescuer is on the dead player's side. A supporter is on
the killer's side. These words indicate eligibility only.

Primary outcome is direction of net yaw change at +32 ticks: positive or
negative 12..150 degrees, else neither. Death or round end before the pose
counts as neither. Fixed primary comparison is signed acoustic features
against an unsigned pulse baseline by summed three-class Brier per eligible
player. Additional signed outcomes are lateral movement over 20 units at
+32 relative to current gaze, and turning then firing in ticks 33..96
without an earlier personal shot since the pause. Fire is any firearm shot
in +1..64. Danger is opposing gun HP received before dealing more through
+128. Deal requires outgoing gun HP and survival through +128. Reply
requires damage to the killer by a rescuer. Trade is the rescuer killing
the killer with a gun and surviving. No common target required for Deal.

Features assume friendly telemetry, roster and estimated sights. For
rescuers use their fallen teammate's pose 16 ticks ago as a friendly
marker. For supporters use the current killer's pose. Only approximate
screen contact can carry rival angle. Acoustic direction is a coarse
replay proxy without any information about hearing, source identity,
attention, communication or intentions. No unseen opponent state in advice.
Within nominal 1100/2000 units, use player_sound steps and firearm
discharges in 125ms bins. Suppress matching in-range friendly emissions
in a bin, ignore self. Locations interpolated through the kill only.
Bearings relative to current gaze include sounds from the player who died.
The full last half-second is available at this replay pause.

Counts includes friendly marker, prior orientation, health, gear, estimated
sight and unsigned counts. Full adds left-minus-right pulse flags for
the latest 16 ticks. Peer substitutes a cyclic living teammate in the same
role or falls back to self. Past uses 16 ticks earlier. Wall adds static
map openness and nonlinear friendly geometry to Counts. Actual adds signed
flags to Wall, Donor rotates the peer's estimated bearings to own frame.
Lag shifts back 16 ticks, Shot and Foot retain one channel. Quiet requires
no estimated enemy screen at the kill, no personal discharge for 32 ticks
and under 12 degrees net yaw change in the last 16 ticks. In quiet cue
contrasts, Step excludes one-sided gun reports. Opposite requires the
friendly marker substantially on the other side. Gains there are net
signed changes relative to Counts. Ranking chooses a player and direction
among at least two quiet peers at the first Actual crossing per round,
then compares all models on that same side at that same pause.

Matched rows use hidden geometry retrospectively, never in forecasts.
Consider quiet players with nearest rival or actual killer at 45..135
degrees off axis and under 1100/1500 units for step/gun. Contrast a
lateral report from that source against no signed net report and no
estimated signal from it. Match across rounds on side, role, source role,
range within 220, angle within 25 and relative ally-marker bearing.
Favor the same map and similar movement. Travel adds a 20-unit caliper
on each actor's quarter-second displacement. Report signed turns,
residuals against Wall, and behavior. No causal interpretation.

Update refits at +32 among rescuers still alive and without personal shots
or opposing gun injury since the kill, killer alive. All outcomes through
the original +128 including Fire. Frozen uses the same earlier Actual inputs
on this risk set. Motion includes updated own state and movement. Marker
adds updated range, approach and alignment to the frozen friendly marker.
Turn adds observed yaw alignment with earlier signed cues. Peer rotates
the whole response. View and Confirm add current estimated enemy screen
to Marker and Turn. Donor and Stale swap the cue under Confirm while
retaining actual rotation. Gun and Step use one channel. No identity or
new opponent information beyond potential sight enters those forecasts.

Grouped ridge holds out teams, tournament and map in Strict, teams and
tournament in Teams and map only in Maps. Intervals resample series at
fixed predictions and matches. Positive gains favor each named model.
Calls report observed minus predicted and median lead in seconds at the
first qualifying clock per round, ties by score and row order. Brier
correct counts the more likely left or right option for signed outcomes,
or positive labels for binary outcomes. Labels can overlap.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, load, norm
from history16 import OUT, development
from rotateroute16 import bootstrap


def wrap(degrees):
    return (degrees + 180) % 360 - 180


def positions(t):
    parts = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f:
            parts.append(dict(f))
    ix = np.concatenate([q["ix"] for q in parts])
    order = ix.argsort()
    np.testing.assert_array_equal(ix[order], np.arange(len(ix)))
    ids = order[t["idx"]]
    np.testing.assert_array_equal(
        np.concatenate([q["kills"] for q in parts])[ids], np.c_[t["r"], t["tick"], t["i"], t["j"]]
    )
    x = np.concatenate([q["x"] for q in parts])[ids]
    np.testing.assert_allclose(x[:, [1, 3]], t["x"])
    e, i = np.where(t["live"] & (np.arange(10) != t["i"][:, None]))
    rescue = i // 5 != t["i"][e] // 5
    t.update(
        later=x[:, 7],
        killer_alive=x[e, 7, t["i"][e], 5] > 0,
        e=e,
        actor=i,
        rescue=rescue,
        slot=t["j"][e],
        past=x[:, :4],
    )
    return x[e, 7, i]


def events(t, raw):
    n = len(t["r"])
    slot = np.arange(10)
    sounds = np.zeros((n, 10, 2, 4, 4), bool)
    own = np.zeros((n, 10, 2, 4))
    emit = np.zeros((n, 10, 2, 10), bool)
    fire, hurt, deal, reply, trade, death = np.full((6, n, 10), 999)
    lo, hi = np.searchsorted(raw[:, 0], [t["r"], t["r"] + 1])
    for k, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, tick, src, dst, gun, kind, amount = raw[a:b].T
        dt = tick - t["tick"][k]
        future = (dt > 0) & (dt <= 128)
        shot = (src >= 0) & (gun == 1) & (kind == 2)
        opp = future & (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
        hp = opp & (kind == 0) & (amount > 0)
        killed = opp & (kind == 1) & (dst == t["i"][k])
        for q, mask, person in [
            (fire, shot & future, src),
            (hurt, hp, dst),
            (deal, hp, src),
            (reply, hp & (dst == t["i"][k]), src),
            (trade, killed, src),
            (death, future & (dst >= 0) & (kind == 1), dst),
        ]:
            np.minimum.at(q[k], person[mask], dt[mask])
        use = (dt > -32) & (dt <= 0) & (src >= 0) & (shot | (kind == 3))
        who = src[use]
        age = -dt[use]
        sound = shot[use].astype(int)
        np.add.at(own[k], (who, sound, age // 8), 1)
        pose = t["past"][k, ::-1, :, :3].copy()
        for u in [2, 1, 0]:
            missing = norm(pose[u]) == 0
            pose[u, missing] = pose[u + 1, missing]
        bins = np.array([0, 8, 16, 32])
        high = bins.searchsorted(age, side="right")
        ratio = ((age - bins[high - 1]) / (bins[high] - bins[high - 1]))[:, None, None]
        loc = pose[high - 1] * (1 - ratio) + pose[high] * ratio
        delta = loc[np.arange(len(who)), who, None] - loc
        near = (norm(delta) <= np.where(sound, 2000, 1100)[:, None]) & (slot != who[:, None])
        theta = np.rad2deg(np.arctan2(delta[:, :, 1], delta[:, :, 0])) - t["x"][k, 1, :, 3]
        direction = ((theta + 45) % 360 // 90).astype(int)
        report, ear = np.where(near)
        flags = np.zeros((2, 10, 2, 4, 4), bool)
        friend = who[report] // 5 == ear // 5
        flags[friend.astype(int), ear, sound[report], age[report] // 8, direction[report, ear]] = True
        sounds[k] = flags[0] & ~flags[1].any(3, keepdims=True)
        # For retrospective checks only.
        m = (age[report] < 16) & ~flags[1, ear, sound[report], age[report] // 8].any(1)
        emit[k, ear[m], sound[report[m]], who[report[m]]] = True
    e, i = t["e"], t["actor"]
    t.update(
        sounds=sounds,
        own=own,
        emit=emit[e, i],
        fire=fire[e, i],
        hurt=hurt[e, i],
        deal=deal[e, i],
        reply=reply[e, i],
        trade=trade[e, i],
        death=death[e, i],
    )


def labels(t, after):
    x = t["x"][t["e"], 1, t["actor"]]
    yaw = wrap(after[:, 3] - x[:, 3])
    angle = np.deg2rad(x[:, 3])
    axis = np.c_[-np.sin(angle), np.cos(angle)]
    side = ((after[:, :2] - x[:, :2]) * axis).sum(1)
    obs = after[:, 5] > 0
    turn = np.sign(yaw) * ((abs(yaw) >= 12) & (abs(yaw) <= 150) & obs)
    move = np.sign(side) * ((abs(side) > 20) & obs)
    fired = (t["fire"] > 32) & (t["fire"] <= 96)
    survive = t["death"] > 128
    assert not ((t["reply"] < 999) & ~t["rescue"]).any()
    y = {}
    for name, q in [("turn", turn), ("move", move), ("commit", turn * fired)]:
        for key, b in [("left", q > 0), ("right", q < 0), ("none", q == 0)]:
            y[name + "_" + key] = b
    y.update(
        fire=t["fire"] <= 64,
        danger=t["hurt"] < t["deal"],
        deal=(t["deal"] < 999) & survive,
        reply=t["reply"] <= 128,
        trade=(t["trade"] <= 128) & survive,
    )
    t.update(turn=turn, obs=obs, move=move, commit=turn * fired)
    return y


def static(d, r, me, mark):
    """Only current listener and reported teammate pose, static map rays."""
    from pathlib import Path

    from sight16 import TriangleMesh, clear, rtcore_scene
    from zephyrview16 import eye, gaze

    start = eye(me)
    end = eye(mark)
    heading = gaze(mark)
    angle = np.deg2rad(me[:, 3, None] + np.arange(-150, 181, 30))
    rays = np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], axis=2)
    space = np.zeros((len(me), 12, 3), float)
    see = np.zeros((len(me), 4), bool)
    for name, ids in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        origins = np.repeat(start[ids], 12, axis=0)
        for k, length in enumerate([250, 600, 1300]):
            space[ids, :, k] = clear(scene, origins, origins + length * rays[ids].reshape(-1, 3)).reshape(-1, 12)
        for k, length in enumerate([0, 250, 600, 1100]):
            marker = end[ids] + heading[ids] * length
            see[ids, k] = clear(scene, start[ids], marker)
            if k:
                see[ids, k] &= clear(scene, end[ids], marker)
        del mesh, scene, tri
    return np.c_[space.mean(2), see]


def design(d, t):
    e, i = t["e"], t["actor"]
    n = len(e)
    row = np.arange(n)
    team = i[:, None] // 5 == np.arange(10) // 5
    live = t["live"][e]
    same = team & live
    ally = same & (np.arange(10) != i[:, None])
    count = ally.sum(1)
    other = (live & ~team).sum(1)
    h = t["past"][e, :, i].astype(float)
    x = t["x"][e, 1].astype(float)
    me = h[:, 3]
    home = t["rescue"]
    anchor = np.where(home, t["j"][e], t["i"][e])
    mark = t["x"][e, (~home).astype(int), anchor].astype(float)
    assert (mark[:, 5] > 0).all()
    theta = np.deg2rad(me[:, 3])
    forward = np.c_[np.cos(theta), np.sin(theta)]
    lateral = np.c_[-np.sin(theta), np.cos(theta)]

    def bearings(d):
        u = d[:, :2] / np.maximum(1, norm(d[:, :2]))[:, None]
        return (u * forward).sum(1), (u * lateral).sum(1)

    rel = mark[:, :3] - me[:, :3]
    gap = norm(rel)
    direct, flank = bearings(rel)
    closeness = np.exp(-gap / 700)
    heading = np.deg2rad(mark[:, 3])
    focus = rel + np.c_[np.cos(heading), np.sin(heading), heading * 0] * 600
    gaze, aim = bearings(focus)
    speed = []
    for a, b in [(0, 1), (1, 2), (2, 3)]:
        shift = h[:, b, :2] - h[:, a, :2]
        yaw = wrap(h[:, b, 3] - h[:, a, 3])
        speed.extend(
            [
                norm(shift) / 60,
                (shift * forward).sum(1) / 60,
                (shift * lateral).sum(1) / 60,
                np.sign(yaw),
                yaw.clip(-60, 60) / 40,
                np.sin(np.deg2rad(yaw)),
                abs(yaw) / 60,
            ]
        )
    centered = abs(wrap(me[:, 3] - h[:, 1, 3])) < 12

    def mean(v):
        return (v * ally).sum(1) / np.maximum(count, 1)

    shots = t["own"][e, :, 1].sum(2)
    ready = (t["weapon"][e, 1, i] != "") & (me[:, 8] > 0) & (me[:, 9] == 0) & (me[:, 14] <= 0)
    close = np.exp(-norm(x[:, :, :3] - me[:, None, :3]) / 650)
    geom = t["geom"][e]
    seen = (geom[:, :, :, :, 3] > 0) & ~team[:, None, None, :]
    visible = seen[row, 1, i]
    prior = seen[row, 0, i]
    watch = visible.any(1)
    shared = seen[:, 1] & ally[:, :, None]
    # Use directional information only from estimated onscreen contacts.
    visible_delta = x[:, :, :2] - me[:, None, :2]
    angle = wrap(np.rad2deg(np.arctan2(visible_delta[:, :, 1], visible_delta[:, :, 0])) - me[:, 3, None])
    side = angle * visible
    base = np.c_[
        np.ones(n),
        home,
        i < 5,
        t["seconds"][e] / 90,
        me[:, 13],
        count / 4,
        other / 5,
        me[:, 5] / 100,
        me[:, 6] / 100,
        me[:, 7] / 5000,
        me[:, 8].clip(0, 30) / 30,
        me[:, 9:12],
        me[:, 14] > 0,
        ready,
        me[:, 4] / 45,
        (h[:, 1, 5] - me[:, 5]) / 100,
        shots[row, i],
        t["own"][e, i, 0].sum(1),
        mean(shots),
        mean(close),
        (close * ally).max(1),
        np.column_stack(speed),
    ]
    screen = np.c_[
        watch,
        visible.sum(1),
        prior.sum(1),
        (prior & visible).any(1),
        shared.any((1, 2)),
        (shared & visible[:, None]).any((1, 2)),
        side.min(1) / 45,
        side.max(1) / 45,
        (visible * geom[row, 1, i, :, 6]).max(1),
    ]
    marker = np.c_[
        gap / 1200,
        closeness,
        direct,
        flank,
        flank * closeness,
        flank * home,
        flank * centered,
        gaze,
        aim,
        aim * home,
        aim * closeness,
        shots[row, anchor],
        mark[:, 14] > 0,
    ]
    bits = t["sounds"]
    pulse = bits[e, i]
    # Reassign among surviving peers in the same role. Fall back to self.
    avail = ally & (np.arange(10) != t["i"][e, None])
    order = (i[:, None] + np.arange(1, 11)) % 10
    peer = np.where(avail.any(1), order[row, avail[row[:, None], order].argmax(1)], i)
    total = pulse.any(-1).reshape(n, -1)
    lateral_bits = pulse[:, :, :, [1, 3]]
    number = lateral_bits.sum(3).reshape(n, -1)
    squad = np.column_stack([mean(bits[e, :, s, b].any(2)) for s in range(2) for b in (0, 1)])

    def signed(v):
        return v[:, :, :, 1].astype(float) - v[:, :, :, 3]

    def interact(value):
        return np.c_[
            value, value * home[:, None], value * centered[:, None], value * watch[:, None], value * closeness[:, None]
        ]

    sig = signed(pulse)

    def cols(v):
        return v[:, :, :2].reshape(n, -1)

    blocks = dict(
        base=base,
        screen=screen,
        marker=marker,
        counts=np.c_[total, number, squad],
        cue=interact(cols(sig)),
        peer=interact(cols(signed(bits[e, peer]))),
        past=interact(sig[:, :, 2:].reshape(n, -1)),
        gun=interact(sig[:, 1, :2]),
        step=interact(sig[:, 0, :2]),
    )
    rays = static(d, t["r"][e], me, mark)
    blocks["map"] = np.c_[
        rays,
        rays[:, 12] * flank,
        rays[:, 14] * aim,
        flank * abs(direct),
        flank * ready,
        flank * watch,
        flank * shots[row, anchor],
        aim * ready,
        aim * centered,
        aim * watch,
        flank * aim,
        closeness**2,
        aim * direct,
    ]
    # When a teammate hears a report on their own left, approximate its
    # direction in the listener's frame using the teammate's public yaw.
    relative = np.deg2rad(x[row, peer, 3] - me[:, 3])
    transform = np.stack([np.sin(relative), np.cos(relative), -np.sin(relative), -np.cos(relative)], 1)
    mapped = (bits[e, peer, :, :2] * transform[:, None, None]).sum(3)
    blocks["translated"] = interact(mapped.reshape(n, -1))
    offsets = {}
    a = 0
    for name, v in blocks.items():
        offsets[name] = np.arange(a, a + v.shape[1])
        a += v.shape[1]
    z = np.column_stack(list(blocks.values())).astype(float)
    assert np.isfinite(z).all()
    specs = {}
    for name, fields in dict(
        friendly="base screen marker",
        counts="base screen marker counts",
        full="base screen marker counts cue",
        peer="base screen marker counts peer",
        past="base screen marker counts past",
        gun="base screen marker counts gun",
        step="base screen marker counts step",
        nomark="base screen counts cue",
    ).items():
        specs[name] = np.concatenate([offsets[k] for k in fields.split()])
    for name, tail in dict(wall="", actual="cue", donor="translated", lag="past", shot="gun", foot="step").items():
        specs[name] = np.concatenate([offsets[k] for k in ("base screen marker counts map " + tail).split()])
    lateral_now = lateral_bits[:, :, :2].any(2).astype(float)
    cue = lateral_now[:, :, 0] - lateral_now[:, :, 1]
    t.update(
        ready=ready,
        travel=norm(h[:, 3, :3] - h[:, 1, :3]),
        gap=gap,
        watch=watch,
        quiet=~watch & (shots[row, i] == 0) & centered,
        stable=centered,
        hero=flank,
        gun=cue[:, 1],
        step=cue[:, 0],
        multi=avail.any(1),
        prior=wrap(me[:, 3] - h[:, 1, 3]),
        hp=me[:, 5],
        shared=shared.any((1, 2)),
    )
    return z, specs


def series_stats(d, r):
    # Equal-observation ratios across bootstrap samples of whole series.
    return bootstrap(d, r)


def normalize(values):
    z = np.column_stack(values)
    return z / np.maximum(1e-12, z.sum(1, keepdims=True))


def predict(p, outcome):
    if outcome in ["turn", "move", "commit"]:
        return normalize([p[outcome + "_" + key] for key in ["left", "right", "none"]])
    return p[outcome][:, None]


def evaluate(d, t, y, split, p, rows):
    e = t["e"]
    r = t["r"][e]
    clock = t["tick"][e]
    active = np.ones(len(e), bool)
    scopes = {
        "all": active,
        "rescue": t["rescue"],
        "support": ~t["rescue"],
        "quiet": t["quiet"],
        "multi": t["multi"],
        "gun": t["gun"] != 0,
        "step": (t["step"] != 0) & (t["gun"] == 0),
    }
    initial = first(t["r"], t["tick"], np.zeros(len(t["r"])), np.ones(len(t["r"]), bool))
    scopes["first"] = np.isin(e, initial)
    if split != "strict":
        scopes = {"all": active}
    for name in ["turn", "move", "commit", "fire", "danger", "deal", "reply", "trade"]:
        if split != "strict" and name not in ("turn", "commit"):
            continue
        truth = predict(y, name)
        probs = {variant: predict(v, name) for variant, v in p.items()}
        loss = {key: ((val - truth) ** 2).sum(1) for key, val in probs.items()}
        for scope, mask in scopes.items():
            if name != "turn" and scope not in ("all", "rescue", "support"):
                continue
            if name in ("reply", "trade") and scope != "rescue":
                continue
            ids = np.flatnonzero(mask)
            stats = series_stats(d, r[ids])
            for model in [
                "full",
                "counts",
                "friendly",
                "past",
                "peer",
                "gun",
                "step",
                "nomark",
                "actual",
                "donor",
                "lag",
                "shot",
                "foot",
            ]:
                ref = "counts" if model in ("full", "counts", "friendly") else "full"
                if model == "actual":
                    ref = "wall"
                if model in ("donor", "lag", "shot", "foot"):
                    ref = "actual"
                if name != "turn" and model in ("nomark", "peer", "past", "donor", "lag", "shot", "foot"):
                    continue
                actual = np.argmax(truth[ids], axis=1) if truth.shape[1] == 3 else truth[ids, 0].astype(int)
                actual_rate = np.mean(actual != 2) if truth.shape[1] == 3 else actual.mean()
                selected = probs[model][ids]
                if selected.shape[1] == 3:
                    guess = selected[:, :2].argmax(1)
                    ok = guess == actual
                    expected = selected[:, :2].max(1)
                else:
                    ok = actual
                    expected = selected[:, 0]
                rows.append(
                    dict(
                        split=split,
                        test="brier",
                        scope=scope,
                        label=name,
                        model=model,
                        ref=ref,
                        n=len(ids),
                        rate=actual_rate,
                        correct=ok.sum(),
                        pred=expected.mean(),
                        brier=loss[model][ids].mean(),
                        **stats((loss[ref] - loss[model])[ids]),
                    )
                )
        if split != "strict" or name not in ["turn", "commit", "fire", "reply", "danger"]:
            continue
        for scope in ("all", "rescue", "support", "quiet"):
            if name == "reply" and scope != "rescue":
                continue
            mask = scopes[scope]
            nround = len(np.unique(r[mask]))
            for variant in ("full", "counts", "actual"):
                z = probs[variant]
                score = z[:, :2].max(1)
                direction = z[:, :2].argmax(1)
                ok = truth[np.arange(len(e)), direction].astype(bool)
                for cut in dict(
                    turn=[0.4, 0.5, 0.6], fire=[0.4, 0.6], danger=[0.25, 0.4], commit=[0.08, 0.12], reply=[0.20, 0.30]
                )[name]:
                    k = first(r, clock, score, mask & (score >= cut))
                    if len(k) < 20:
                        continue
                    good = k[ok[k]]
                    lag = (
                        t[dict(commit="fire", fire="fire", danger="hurt", reply="reply").get(name, "fire")][good]
                        if name != "turn"
                        else np.full(len(good), 32)
                    )
                    rows.append(
                        dict(
                            split=split,
                            test="calls",
                            scope=scope,
                            label=name,
                            model=variant,
                            n=len(k),
                            cut=cut,
                            rounds=nround,
                            correct=len(good),
                            pred=score[k].mean(),
                            rate=ok[k].mean(),
                            lead=np.median(lag) / 64 if len(lag) else np.nan,
                            long=(lag >= 64).sum(),
                            reply=y["reply"][k].sum(),
                            danger=y["danger"][k].sum(),
                            deal=y["deal"][k].sum(),
                            fire=y["fire"][k].sum(),
                            **series_stats(d, r[k])(ok[k] - score[k]),
                        )
                    )
                    if (name, scope, variant, cut) == ("turn", "all", "full", 0.4):
                        for bit in (ok & y["reply"], ~ok & y["danger"]):
                            a = k[bit[k] & ~t["watch"][k] & ((t["gun"][k] != 0) | (t["step"][k] != 0))]
                            if len(a):
                                u = a[score[a].argmax()]
                                print(
                                    "case r,tick,slot,rescue,sign,p,gun,step,turn,shot,in,out,reply",
                                    r[u],
                                    clock[u],
                                    t["actor"][u],
                                    t["rescue"][u],
                                    1 - 2 * direction[u],
                                    score[u],
                                    t["gun"][u],
                                    t["step"][u],
                                    t["turn"][u],
                                    t["fire"][u],
                                    t["hurt"][u],
                                    t["deal"][u],
                                    t["reply"][u],
                                )


def behavior(d, t, y, p, rows):
    e = t["e"]
    r = t["r"][e]
    clock = t["tick"][e]
    for signal in ("gun", "step"):
        sign = t[signal]
        base = (sign != 0) & t["quiet"]
        if signal == "step":
            base &= t["gun"] == 0
        t["prior"]
        for scope, mask in dict(
            all=base, rescue=base & t["rescue"], support=base & ~t["rescue"], opposite=base & (t["hero"] * sign < -0.5)
        ).items():
            for mode in ["all_cues", "first_cue"]:
                ids = np.flatnonzero(mask)
                if mode == "first_cue":
                    ids = first(r, clock, np.zeros(len(r)), mask)
                if len(ids) < 20:
                    continue
                stats = series_stats(d, r[ids])
                for outcome in ["turn", "move", "commit"]:
                    signed = t[outcome][ids] * sign[ids]
                    pred = predict(p["counts"], outcome)[ids]
                    expected = (pred[:, 0] - pred[:, 1]) * sign[ids]
                    rows.append(
                        dict(
                            split="strict",
                            test=mode,
                            scope=scope,
                            model=signal,
                            label=outcome,
                            n=len(ids),
                            correct=(signed > 0).sum(),
                            opposite=(signed < 0).sum(),
                            rate=signed.mean(),
                            pred=expected.mean(),
                            fire=y["fire"][ids].sum(),
                            danger=y["danger"][ids].sum(),
                            deal=y["deal"][ids].sum(),
                            reply=y["reply"][ids].sum(),
                            **stats(signed - expected),
                        )
                    )


def geometry_audit(d, t, y, p, rows):
    """Retrospective only. Never use unseen opponents for player forecasts."""
    e = t["e"]
    i = t["actor"]
    r = t["r"][e]
    pos = t["x"][e, 1]
    row = np.arange(len(i))
    live = t["live"][e]
    side = i // 5
    rival = (side[:, None] != np.arange(10) // 5) & live
    delta = pos[:, :, :3] - pos[row, i, None, :3]
    nearest = np.where(rival, norm(delta), np.inf).argmin(1)
    for focus in ["nearest", "killer"]:
        j = nearest if focus == "nearest" else t["i"][e]
        v = delta[row, j]
        dist = norm(v)
        angle = wrap(np.rad2deg(np.arctan2(v[:, 1], v[:, 0])) - pos[row, i, 3])
        sign = np.sign(angle)
        speed = norm(pos[row, j, :3] - t["x"][e, 0, j, :3])
        slope = sign * t["hero"]
        movement = t["travel"]
        arena = d["map"].to_numpy()[r]
        observed = t["quiet"] & (abs(angle) >= 45) & (abs(angle) < 135) & (dist < 1500)
        if focus == "killer":
            observed &= t["rescue"]
        for channel, key in [(0, "step"), (1, "gun")]:
            if focus == "killer" and channel == 0:
                continue
            active = observed & (dist <= 1100 if channel == 0 else True)
            selected = active & t["emit"][row, channel, j] & (t[key] == sign)
            silent = active & (t[key] == 0) & ~t["emit"][row, channel, j]
            if channel == 0:
                selected &= t["gun"] == 0
                silent &= t["gun"] == 0
            if focus == "nearest":
                silent &= (t["gun"] == 0) & (t["step"] == 0)
            a = np.flatnonzero(selected)
            b = np.flatnonzero(silent)
            if len(a) < 10 or len(b) < 10:
                continue
            # Cross-round, exact side, role and whether nearest is the killer.
            matched_role = t["rescue"].astype(int) * 2 + (j == t["i"][e])
            risk = np.c_[
                dist / 200,
                abs(angle) / 20,
                slope,
                t["gap"] / 600,
                speed / 30,
                movement / 30,
                t["prior"] * sign / 12,
                t["shared"],
                t["hp"] / 100,
                t["ready"],
            ]
            edges = []
            for q in a:
                ok = (
                    (side[b] == side[q])
                    & (matched_role[b] == matched_role[q])
                    & (r[b] != r[q])
                    & (abs(dist[b] - dist[q]) < 220)
                    & (abs(abs(angle[b]) - abs(angle[q])) < 25)
                    & (abs(slope[b] - slope[q]) < 0.6)
                )
                ids = b[ok]
                score = norm(risk[q] - risk[ids]) + 0.5 * (arena[ids] != arena[q])
                edges.extend(zip(score, np.repeat(q, len(ids)), ids, strict=True))
            for variant in ["range", "travel"]:
                used = set()
                pairs = []
                for _, a1, b1 in sorted(edges):
                    if a1 in used or b1 in used:
                        continue
                    if variant == "travel" and (
                        abs(speed[a1] - speed[b1]) > 20 or abs(movement[a1] - movement[b1]) > 20
                    ):
                        continue
                    pairs.append((a1, b1))
                    used.update((a1, b1))
                if len(pairs) < 10:
                    continue
                left, right = np.array(pairs).T
                k = np.r_[left, right]
                stats = bootstrap(d, r[k])
                base = predict(p["wall"], "turn")
                pred = (base[:, 0] - base[:, 1]) * sign
                values = dict(
                    turn=t["turn"] * sign,
                    residual=t["turn"] * sign - pred,
                    fire=y["fire"],
                    deal=y["deal"],
                    risk=y["danger"],
                    speed=speed,
                    range=dist,
                    marker=slope,
                )
                if focus == "killer":
                    values["reply"] = y["reply"]
                for action, value in values.items():
                    l = value[left].astype(float)
                    v2 = value[right].astype(float)
                    contrast = 2 * np.r_[l - l.mean(), v2.mean() - v2] + l.mean() - v2.mean()
                    rows.append(
                        dict(
                            split="audit",
                            test="match_" + variant,
                            scope=focus,
                            label=action,
                            model=key,
                            n=len(l),
                            rate=l.mean(),
                            control=v2.mean(),
                            **stats(contrast),
                        )
                    )


def recommendations(d, t, y, p, rows):
    """At most one actor plus one direction per side and kill, fixed alert clocks."""
    e = t["e"]
    r = t["r"][e]
    tick = t["tick"][e]
    group = 2 * e + t["rescue"].astype(int)
    mask = t["quiet"]
    choices = np.bincount(group, mask.astype(int), minlength=2 * len(t["r"]))
    mask = mask & (choices[group] >= 2)
    for outcome in ["turn", "commit"]:
        target = t[outcome]
        pred = {key: predict(p[key], outcome) for key in ("actual", "wall", "donor", "lag", "foot", "shot")}
        idx = {}
        for key, z in pred.items():
            selected = first(group, tick, z[:, :2].max(1), mask)
            table = np.full(len(choices), -1)
            table[group[selected]] = selected
            idx[key] = table
        current = pred["actual"][:, :2].max(1)
        for cutoff in [0, 0.35, 0.45] if outcome == "turn" else [0, 0.08, 0.12]:
            a = first(r, tick, current, mask & (current >= cutoff))
            if len(a) < 20:
                continue
            stats = bootstrap(d, r[a])

            def success(key, a=a, target=target, pred=pred, idx=idx):
                k = idx[key][group[a]]
                assert (k >= 0).all()
                expected = 1 - 2 * pred[key][k, :2].argmax(1)
                return k, target[k] == expected

            _, ref = success("wall")
            for key in pred:
                k, ok = success(key)
                rows.append(
                    dict(
                        split="strict",
                        test="ranking",
                        scope="quiet",
                        model=key,
                        label=outcome,
                        cut=cutoff,
                        n=len(k),
                        correct=ok.sum(),
                        rate=ok.mean(),
                        control=ref.mean(),
                        pred=pred[key][k, :2].max(1).mean(),
                        changed=(k != idx["wall"][group[a]]).sum(),
                        fire=y["fire"][k].sum(),
                        deal=y["deal"][k].sum(),
                        danger=y["danger"][k].sum(),
                        reply=y["reply"][k].sum(),
                        **stats(ok.astype(float) - ref),
                    )
                )


def update(d, t, y, x, forms, after, rows):
    """New clock. Public killer survival and own continuing inactivity."""
    from bayview16 import fit

    e = t["e"]
    i = t["actor"]
    k = np.flatnonzero(t["rescue"] & t["obs"] & t["killer_alive"] & (t["hurt"] > 32) & (t["fire"] > 32))
    r = t["r"][e[k]]
    tick = t["tick"][e[k]] + 32
    now = after[k].astype(float)
    old = t["x"][e[k], 1, i[k]].astype(float)
    mark = t["x"][e[k], 0, t["j"][e[k]]].astype(float)
    diff = mark[:, :3] - now[:, :3]
    delta = now[:, :3] - old[:, :3]
    rot = wrap(now[:, 3] - old[:, 3])
    sweep = np.deg2rad(rot)
    towards = np.deg2rad(now[:, 3])
    face = np.c_[np.cos(towards), np.sin(towards)]
    dist = norm(diff)
    look = (face * diff[:, :2]).sum(1) / np.maximum(1, dist)
    current = np.c_[now[:, 5] / 100, now[:, 8] / 30, now[:, 9:12], now[:, 14] > 0]
    mobility = np.c_[
        delta[:, 2] / 110,
        norm(delta) / 110,
        (delta[:, :2] * face).sum(1) / 110,
        abs(rot) / 90,
        np.sin(sweep),
        np.cos(sweep),
        abs(rot) > 12,
        abs(rot) > 45,
    ]
    progress = (t["gap"][k] - dist) / 110
    close = np.exp(-dist / 550)
    geometry = np.c_[
        dist / 1200,
        close,
        look,
        progress,
        look * progress,
        close * look,
        look > 0.9,
        look > 0.97,
        t["hero"][k] * np.sin(sweep),
    ]

    def align(g):
        return np.c_[g * np.sin(sweep), g * t["turn"][k], g * t["turn"][k] * close, g * np.sin(sweep) * look]

    candidates = np.arange(len(k))
    rank = np.roll(candidates, -1)
    peer = np.where(e[k][rank] == e[k], rank, np.searchsorted(e[k], e[k]))
    cue = np.c_[align(t["gun"][k]), align(t["step"][k])]
    oldx = x[k][:, forms["actual"]]
    blocks = [oldx, current, mobility, geometry, cue, cue[peer]]
    matrix = np.column_stack(blocks).astype(float)
    ends = np.cumsum([a.shape[1] for a in blocks])
    specs = {
        name: np.arange(col) for name, col in zip(["frozen", "kit", "motion", "marker", "turn"], ends[:5], strict=True)
    }
    specs["peer"] = np.r_[0 : ends[3], ends[4] : ends[5]]
    from salalbank16 import geometry as scene

    fresh = np.unique(e[k])
    v = scene(d, t["later"][fresh, None], t["r"][fresh], t["seconds"][fresh, None] + 0.5)[:, 0]
    uid = np.searchsorted(fresh, e[k])
    personal = v[uid, i[k]]
    rival = np.arange(10) // 5 != i[k, None] // 5
    shown = (personal[:, :, 3] > 0) & rival
    glimpse = np.c_[shown.sum(1), shown.any(1), (personal[:, :, 6] * shown).max(1), (personal[:, :, 7] * shown).max(1)]
    # Swap only the cue, preserving this actor's actual rotation.
    perm = np.c_[align(t["gun"][k][peer]), align(t["step"][k][peer])]
    past = t["sounds"][e[k], i[k], :, 2:].any(2).astype(float)
    lag = np.c_[align(past[:, 1, 1] - past[:, 1, 3]), align(past[:, 0, 1] - past[:, 0, 3])]
    start = matrix.shape[1]
    matrix = np.c_[matrix, glimpse, perm, lag]
    specs["view"] = np.r_[specs["marker"], start : start + 4]
    specs["confirm"] = np.r_[specs["turn"], start : start + 4]
    specs["donor"] = np.r_[specs["view"], start + 4 : start + 12]
    specs["stale"] = np.r_[specs["view"], start + 12 : start + 20]
    specs["gun"] = np.r_[specs["view"], ends[3] : ends[3] + 4]
    specs["step"] = np.r_[specs["view"], ends[3] + 4 : ends[4]]
    events = dict(
        reply=y["reply"][k] & (t["reply"][k] > 32),
        trade=y["trade"][k] & (t["trade"][k] > 32),
        fire=t["fire"][k] <= 128,
        danger=y["danger"][k],
        deal=y["deal"][k] & (t["deal"][k] > 32),
    )
    target = np.column_stack(list(events.values())).astype(float)
    pred = fit(d, r, matrix, target, specs)
    for scope, m in {
        "all": np.ones(len(k), bool),
        "lateral": (t["gun"][k] != 0) | (t["step"][k] != 0),
        "multiple": peer != candidates,
    }.items():
        if not m.any():
            continue
        stats = bootstrap(d, r[m])
        for q, (key, v) in enumerate(events.items()):
            for model, ref in [
                ("turn", "frozen"),
                ("marker", "motion"),
                ("turn", "marker"),
                ("turn", "peer"),
                ("confirm", "view"),
                ("confirm", "donor"),
                ("confirm", "stale"),
                ("confirm", "gun"),
                ("confirm", "step"),
            ]:
                loss = (pred[model][m, q] - v[m]) ** 2
                base = (pred[ref][m, q] - v[m]) ** 2
                rows.append(
                    dict(
                        test="update",
                        scope=scope,
                        split="strict",
                        n=m.sum(),
                        model=model,
                        ref=ref,
                        label=key,
                        rate=v[m].mean(),
                        brier=loss.mean(),
                        **stats(base - loss),
                    )
                )
    for cut in [0.12, 0.20, 0.30]:
        for model in ("frozen", "marker", "turn", "confirm"):
            score = pred[model][:, 0]
            ids = first(r, tick, score, score >= cut)
            if len(ids) < 12:
                continue
            result = events["reply"][ids]
            times = t["reply"][k[ids[result]]] - 32
            rows.append(
                dict(
                    test="update_calls",
                    scope="all",
                    label="reply",
                    model=model,
                    cut=cut,
                    n=len(ids),
                    rounds=len(np.unique(r)),
                    correct=result.sum(),
                    pred=score[ids].mean(),
                    rate=result.mean(),
                    lead=np.median(times) / 64 if len(times) else np.nan,
                    long=(times >= 64).sum(),
                    trade=events["trade"][ids].sum(),
                    danger=events["danger"][ids].sum(),
                    deal=events["deal"][ids].sum(),
                    **bootstrap(d, r[ids])(result - score[ids]),
                )
            )


def main():
    d = development()[0]
    t, raw = load()
    after = positions(t)
    events(t, raw)
    y = labels(t, after)
    x, forms = design(d, t)
    rows = []
    for split, p in forecast(d, {"r": t["r"][t["e"]]}, x, forms, y):
        evaluate(d, t, y, split, p, rows)
        if split == "strict":
            behavior(d, t, y, p, rows)
            geometry_audit(d, t, y, p, rows)
            recommendations(d, t, y, p, rows)
    update(d, t, y, x, forms, after, rows)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "elderberryview.csv", index=False, float_format="%.8f")
    print(
        frame.query("test=='brier' and model=='full' and (scope=='all' or (split=='strict' and label=='turn'))")[
            ["split", "scope", "label", "n", "brier", "gain", "low", "high"]
        ].to_string(index=False)
    )
    print(
        frame.query("test=='calls' and model=='full' and scope=='all'")[
            ["label", "cut", "n", "rounds", "correct", "pred", "rate", "lead", "fire", "danger", "deal", "reply"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
