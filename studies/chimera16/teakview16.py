"""Response timing at 16 and 32 ticks after Cedar. Development only.

Primary fixed in advance: Ebony-blind helpers at +16 with vs without an
anonymous in-range gun event during +1..16. Compare matched change in
advancing >20 units toward a frozen friendly marker in +16..32 against
-16..0. Death or round ending without an observed advance is zero.

Clock 0 is the first 8-tick grid strictly after an ally death, 1..8 ticks
later, at Cedarviewlink. Require surviving helper, ongoing round, original
killer alive by public roster and no estimated sight or own fire through
Ebony's +16 decision. Retain only scheduled +32 samples (age 72 absent).
The friendly marker is a last contact estimated in the fallen teammate's
view or 600 units down their last gaze, assumed communicated. Matching
uses the same series, map, side and marker availability, greedy nearest
initial geometry, speed, HP, public roster, prior pulses, movement and
held risk in distinct rounds. Tight lowers the distance bound. Fresh
removes previous gun cues. Timing uses early-only against late-only.
Recipient contrasts personal-only vs teammate-only. Within compares one
discordant pair per death. Adjusted also matches on recent state and risk
at +16, potentially overcontrolling the exposure. Onward matches actual
advancers versus others among listeners with the gun cue.

Anonymous sounds are Ebony's step messages or gun events within 1100
or 2000 units respectively with no friendly in-range source in that bin.
They do not establish audibility, attention, communication or intent.
Rotation is angular improvement >10 degrees toward the frozen marker
from gaze change alone. Advance uses 3D distance closed. Outcomes start
strictly after +32 and stop at the original teammate death+128 ticks or
round end. Linked is firearm HP in either direction with their killer.
First_hit requires dealing HP to the killer before receiving from them.
Trade_late means killing the killer by gun, surviving through that tick.
Hold adds survival through horizon. Lost means dying after linked contact
without trading. Balance and net use hold minus lost. Late adds >32 ticks
lead until linked contact and no personal shot in the first 16 ticks.

Bearing and side are separate spectator-only diagnostics never used in
forecast inputs. Recover the first qualifying cue location, freeze its
bearing at +16 and evaluate the actual response among players still at
risk of moving through +32. Compare actual sources with nonemitters at
least 30 degrees away, matching yaw errors, distance and closeness to
the marker. Balanced and tight use squared distance thresholds 4 and
1.5. Aligned also limits marker and heading differences. Killer and
different split by source. Side matches opposite emitter offsets of
15..120 degrees within series, map, side and marker type. Compare signed
yaw changes after matching heading, speed, distance, offset magnitude
and prior yaw. Tight restricts heading and prior yaw imbalance to ten
degrees. These contrasts remain subject to selection and map effects.

Forecasts at +32 retain living helper and killer in ongoing rounds. No
private link history selects forecasts. Quiet adds no current estimated
sight, shot or received firearm damage since +16. First uses the highest
gate_full score for linked contact at the first quiet pause per round.
Held ridge fits exclude teams, tournament and map. Freeze uses +16
state and pulses refit on the same risk set. Motion adds actual changes
to +32. Updated refreshes public counts, friendly gear, aim, own fire,
injury and possible current sight (walls, field, scope, smoke and flash).
Active adds movement. Full adds movement interactions with prior pulses.
Actual probes current static access to the nine frozen Cedarviewlink
corridor samples. Held uses +16 projection, Counter substitutes peer
displacement, Reverse negates it. Gate multiplies predicted any-contact
risk by a conditional model trained among training contacts only.

Positive score gain means lower Brier, or lower MSE for net. Alerts
use first threshold per round and highest qualifying score. A hits, B
mean prediction. Lead is median seconds on hits, Half and Second count
hits beyond 32 and 64 ticks. Series bootstrap intervals hold matches and
predictions fixed. Secondary comparisons exploratory, not causal.
"""

import numpy as np
import pandas as pd
from bayview16 import fit
from cedarview16 import closest, events, first
from cedarviewlink16 import conditional
from history16 import OUT, development
from perception16 import frame
from recoverfield16 import rays
from refugegrid16 import read
from rotateroute16 import bootstrap
from zephyrview16 import angle, eye, gaze


def norm(x):
    return np.linalg.norm(x, axis=1)


def shift(p0, p1, aim):
    target = aim - eye(p0)
    turn = angle(gaze(p0), target) - angle(gaze(p1), target)
    advance = norm(target) - norm(aim - eye(p1))
    speed = norm(eye(p1) - eye(p0)) * 4
    return np.c_[advance, turn, speed]


def sample():
    d = development()[0]
    z = read()
    with np.load(OUT / "cedarviewlink-local.npz") as f:
        t = dict(f)
    with np.load(OUT / "ebonyview-local.npz") as f:
        w = dict(f)
    keep = w["blind"] & np.isin(w["age"] + 16, z["off"])
    u = {k: v[keep] for k, v in w.items()}
    u["index"] = np.flatnonzero(keep)
    r, e, i, j, src, age = [u[k] for k in ("r", "e", "i", "j", "src", "age")]
    for name in ("r", "e", "i", "j"):
        np.testing.assert_array_equal(t[name][src], u[name])
    offsets = age[:, None] + [-32, -16, 0, 16]
    q = z["off"].searchsorted(offsets)
    np.testing.assert_array_equal(z["off"][q], offsets)
    pose = z["x"][e[:, None], q, i[:, None]]
    past, old, middle, end = pose.transpose(1, 0, 2)
    assert (pose[:, :3, 5] > 0).all()
    through = age + 16 < z["remaining"][e]
    live = through & (end[:, 5] > 0)
    # Use shared marker fixed at initial pause for all three windows.
    changes = [shift(a, b, u["aim"]) for a, b in [(past, old), (old, middle), (middle, end)]]
    changes[-1][~live] = 0
    pre, early, post = changes
    u["advance_before"] = pre[:, 0] > 20
    u["advance_early"] = early[:, 0] > 20
    u["advance_post"] = post[:, 0] > 20
    u["turn_before"] = pre[:, 1] > 10
    u["turn_post"] = post[:, 1] > 10
    u["brake"] = live & (post[:, 2] < early[:, 2] - 60)
    u["back"] = post[:, 0] < -20
    u["through"] = live
    u["change"] = u["advance_post"].astype(float) - u["advance_before"]
    u["turn_change"] = u["turn_post"].astype(float) - u["turn_before"]
    u["accelerate"] = post[:, 0] - pre[:, 0]
    u["risk_initial"] = t["fire_link"][src]
    u["initial_gap"] = t["gap"][src]
    u["initial_speed"] = t["speed"][src]
    u["initial_error"] = t["error"][src]
    u["prior_shots"] = t["gun24"][src]
    u["ready_initial"] = t["ready"][src]
    u["previous"] = t["gun24"][src] > 0
    with np.load(OUT / "ebonyview-scene-local.npz") as f:
        g = f["e"].searchsorted(e)
        np.testing.assert_array_equal(f["e"][g], e)
        pulse = f["heard"]
        own = pulse[g, i]
        np.testing.assert_array_equal(own[:, 1].any(1), u["loud"])
        np.testing.assert_array_equal(own[:, 0].any(1), u["steps"])
        u["early_gun"] = own[:, 1, 0]
        u["late_gun"] = own[:, 1, 1]
        peer = u["peer"]
        teammate = t["i"][np.maximum(peer, 0)]
        u["peer_loud"] = (peer >= 0) & pulse[g, teammate, 1].any(1)
        u["peer_step"] = (peer >= 0) & pulse[g, teammate, 0].any(1)
    ev, fall, killer, _ = events(d, z)
    opponent = killer[r, j]
    refresh = u["clock"] + 16
    assert ((fall[r, i] > u["clock"]) & (fall[r, opponent] > u["clock"])).all()
    assert np.array_equal(live, through & (fall[r, i] > refresh))
    u["eligible"] = live & (fall[r, opponent] > refresh)
    u["early_shot"] = u["fire"] <= 16
    u["early_damage"] = u["exchange"] <= 16
    u["early_hit"] = u["incoming"] <= 16
    u["early_opportunity"] = u["delay"] <= 16
    # Build future labels from raw events, including repeat contacts
    # after an earlier exchange. No inferred actor constraints for inputs.
    lr, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    future = np.full((len(r), 5), 999)
    last = u["death"] + 128
    for k in np.flatnonzero(live):
        _, tick, who, whom, gun, kind, hp = ev[lr[k] : hi[k]].T
        after = (tick > refresh[k]) & (tick <= last[k]) & (gun == 1)
        deal = after & (kind == 0) & (who >= 0) & (whom >= 0) & (hp > 0) & (who // 5 != whom // 5)
        out = deal & (who == i[k])
        inc = deal & (whom == i[k])
        masks = [after & (kind == 2) & (who == i[k]), out, inc, out & (whom == opponent[k]), inc & (who == opponent[k])]
        for b, valid in enumerate(masks):
            future[k, b] = (tick[valid] - refresh[k]).min(initial=999)
    for key, new in zip(("fire", "outgoing", "incoming", "answer", "from_killer"), future.T, strict=True):
        valid = (u[key] > 16) & live
        np.testing.assert_array_equal(new[valid], np.where(u[key][valid] == 999, 999, u[key][valid] - 16))
    shot, deal, harm, answer, hurt = future.T
    later = np.minimum(answer, hurt)
    trade = (u["wait"] > 16) & (u["wait"] < 999)
    assert not (trade & (later == 999)).any()
    u.update(later=later, shot=shot, hit=harm, dealt=deal, trade_time=np.where(trade, u["wait"] - 16, 999))
    outcomes = dict(
        linked=later < 999,
        first_hit=answer < hurt,
        trade_late=trade,
        hold=trade & (u["selfdeath"] == 999),
        lost=(later < 999) & ~trade & (u["selfdeath"] < 999),
        takes=harm < 999,
        acts=shot < 999,
        alive=u["selfdeath"] == 999,
        won=u["won"],
    )
    u.update(outcomes)
    u["balance"] = u["hold"].astype(float) - u["lost"]
    return d, t, z, u, pose, changes, outcomes


def contrast(d, u, rows, scope, left, right, test="match"):
    if len(left) < 10:
        return
    boot = bootstrap(d, u["r"][left])
    for name in (
        "initial_gap",
        "initial_speed",
        "initial_error",
        "risk_initial",
        "prior_shots",
        "advance_before",
        "advance_early",
        "advance_post",
        "change",
        "turn_change",
        "accelerate",
        "brake",
        "back",
        "through",
        "early_shot",
        "early_damage",
        "linked",
        "acts",
        "first_hit",
        "trade_late",
        "alive",
        "balance",
        "won",
    ):
        a = u[name][left].astype(float)
        b = u[name][right].astype(float)
        rows.append(dict(test=test, scope=scope, label=name, n=len(left), a=a.mean(), b=b.mean(), **boot(a - b)))


def matched(d, t, u, changes, rows):
    src = u["src"]
    group = d.groupby(["series", "map"]).ngroup().to_numpy()[u["r"]]
    code = (group * 2 + (u["i"] < 5)) * 2 + t["known"][src]
    cov = np.c_[
        u["initial_speed"] / 100,
        u["initial_gap"] / 400,
        u["initial_error"] / 45,
        t["allies"][src],
        t["foes"][src],
        u["risk_initial"] / 0.18,
        t["hp"][src] / 55,
        u["prior_shots"],
        changes[0][:, 1] / 45,
        changes[0][:, 0] / 45,
    ]
    n = len(src)
    peer = u["peer"] >= 0
    allrows = np.ones(n, bool)
    for name, valid, on in [
        ("primary", allrows, u["loud"]),
        ("fresh", ~u["previous"], u["loud"]),
        ("timing", u["early_gun"] ^ u["late_gun"], u["early_gun"]),
        ("recipient", peer & (u["loud"] ^ u["peer_loud"]), u["loud"]),
        ("steps", allrows, u["steps"]),
        ("adjusted_step", allrows, u["steps"]),
        ("adjusted_gun", allrows, u["loud"]),
        ("peer", peer, u["peer_shot"]),
        ("peer_cue", peer & ~u["loud"], u["peer_loud"]),
        ("onward", u["loud"] & u["eligible"], u["advance_post"]),
    ]:
        i = np.flatnonzero(valid & on)
        j = np.flatnonzero(valid & ~on)
        pairs = pd.DataFrame(dict(i=i, g=code[i])).merge(pd.DataFrame(dict(j=j, g=code[j])), on="g")
        a = pairs.i.to_numpy()
        b = pairs.j.to_numpy()
        feat = cov
        if name.startswith("adjusted"):
            extra = u["loud"] if name == "adjusted_step" else u["steps"]
            feat = np.c_[feat, t["step24"][src], u["touch_lane_link"] / 0.12, extra, u["ready"]]
        if name == "onward":
            feat = np.c_[feat, changes[1][:, 0] / 45, changes[1][:, 1] / 55, u["touch_lane_link"] / 0.16, u["ready"]]
        dist = norm(feat[a] - feat[b])
        taken = set()
        chosen = []
        for h in np.argsort(dist, kind="stable"):
            if dist[h] > 2.5:
                break
            ra, rb = u["r"][a[h]], u["r"][b[h]]
            if ra == rb or ra in taken or rb in taken:
                continue
            chosen.append(h)
            taken.update((ra, rb))
        if len(chosen) < 10:
            continue
        contrast(d, u, rows, name, a[chosen], b[chosen])
        if name == "primary":
            q = np.asarray(chosen)[dist[chosen] <= 1.7]
            contrast(d, u, rows, "tight", a[q], b[q])
    # One discordant listener pair per death. Minimize initial state
    # distance using no future behavior to select members.
    for name in ("loud", "steps"):
        i = np.flatnonzero(u[name])
        j = np.flatnonzero(~u[name])
        pairs = pd.DataFrame(dict(i=i, g=u["e"][i])).merge(pd.DataFrame(dict(j=j, g=u["e"][j])), on="g")
        a, b = pairs.i.to_numpy(), pairs.j.to_numpy()
        dist = norm(cov[a] - cov[b])
        pick = first(u["e"][a], np.zeros(len(a)), -dist)
        contrast(d, u, rows, name, a[pick], b[pick], "within")
        q = pick[dist[pick] <= 3]
        contrast(d, u, rows, name + "_tight", a[q], b[q], "within")


def screen(d, z, v):
    """Estimated eyes at +32 only, with no positions copied for unseen actors."""
    unique, b, a = np.unique(v["e"], return_index=True, return_inverse=True)
    age = v["age"][b] + 16
    frame_end = z["x"][unique, z["off"].searchsorted(age)]
    seconds = (z["tick"][unique] + age - z["start"][unique]) / 64
    wall, smoke = rays(d.iloc[v["r"][b]].reset_index(drop=True), frame_end, seconds)
    side = np.arange(10) // 5
    seen = (
        frame(frame_end, frame_end[:, :, 10] > 0)[1]
        & wall
        & ~smoke
        & (side[:, None] != side)
        & (frame_end[:, :, 14, None] <= 0)
    )
    i = v["i"]
    mask = seen[a, i]
    _, _, parts = closest(frame_end[a], mask, i)
    now = mask.any(1)
    v["sight"] = now
    return parts


def exposure(d, v, pose, alt, theta):
    """Same frozen marker samples as Ebony. Re-evaluate after motion."""
    from pathlib import Path

    from sight16 import TriangleMesh, clear, rtcore_scene
    from zephyrview16 import unit

    marker = v["marker"]
    direction = unit(v["aim"] - marker)
    side = unit(np.c_[-direction[:, 1], direction[:, 0], np.zeros(len(marker))])
    phi = np.deg2rad([-12, 0, 12])
    beam = direction[:, None] * np.cos(phi)[None, :, None] + side[:, None] * np.sin(phi)[None, :, None]
    radius = norm(v["aim"] - marker).clip(180, 1500)
    end = (
        marker[:, None, None, :]
        + beam[:, :, None] * radius[:, None, None, None] * np.asarray([0.5, 1, 1.5])[None, None, :, None]
    ).reshape(len(marker), 9, 3)
    now = eye(pose[:, 3])
    before = eye(pose[:, 2])
    wrong = before + alt
    flipped = 2 * before - now
    start = np.stack([now, wrong, flipped], 1)
    err = angle(np.repeat(gaze(pose[:, 3]), 9, 0), (end - now[:, None]).reshape(-1, 3)).reshape(len(now), 9)
    lanes = np.zeros((len(now), 3, 9), bool)
    for name, ix in d.iloc[v["r"]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        dest = end[ix].reshape(-1, 3)
        valid = clear(scene, np.repeat(marker[ix], 9, 0), dest)
        for col in range(3):
            lanes[ix, col] = (valid & clear(scene, np.repeat(start[ix, col], 9, 0), dest)).reshape(-1, 9)
        del mesh, scene, tri
    v["opening"] = (v["arc"] == 0) & lanes[:, 0].any(1)
    v["break"] = (v["arc"] > 0) & ~lanes[:, 0].any(1)

    def features(access):
        align = (access * np.exp(-err / 12)).max(1)
        mass = access.mean(1)
        return np.c_[
            mass,
            mass > 0,
            align,
            mass - v["arc"],
            (v["arc"] == 0) & (mass > 0),
            (v["arc"] > 0) & (mass == 0),
            mass * v["known"],
        ]

    return {
        "actual": features(lanes[:, 0]),
        "counter": features(lanes[:, 1]),
        "reverse": features(lanes[:, 2]),
        "held": features(theta[:, 1]),
    }


def design(d, t, z, v, pose, changes):
    src = v["src"]
    e = v["e"]
    i = v["i"]
    age = v["age"]
    mid = z["x"][e, z["off"].searchsorted(age)]
    end = z["x"][e, z["off"].searchsorted(age + 16)]
    np.testing.assert_array_equal(end[np.arange(len(i)), i], pose[:, 3])
    side = np.arange(10) // 5 == i[:, None] // 5
    others = side & (end[:, :, 5] > 0) & (np.arange(10) != i[:, None])
    offset = (np.arange(10) - i[:, None]) % 5
    peer = np.where(others.any(1), np.where(others, offset, 10).argmin(1), i)
    v["has_other"] = peer != i
    b = np.arange(len(i))
    alt = shift(mid[b, peer], end[b, peer], v["aim"])
    with np.load(OUT / "ebonyview-scene-local.npz") as f:
        pulses = f["heard"]
        idx = f["e"].searchsorted(e)
        signal = pulses[idx, i]
        other = pulses[idx, peer]
    with np.load(OUT / "cedarview-cues-local.npz") as f:
        old = f["heard"][f["e"].searchsorted(e), i, :, :2][:, :, ::-1]
    with np.load(OUT / "ebonyview-rays-local.npz") as f:
        np.testing.assert_array_equal(f["src"][v["index"]], src)
        lanes = f["lanes"][v["index"], :3]
        alignment = np.exp(-f["angle"][v["index"]] / 12)

    def state(x):
        live = x[:, :, 5] > 0
        friendly = live & side
        player = x[b, i]
        return np.c_[
            friendly.sum(1),
            (live & ~side).sum(1),
            (x[:, :, 5] * friendly).sum(1) / 100,
            (x[:, :, 7] * friendly).sum(1) / 5000,
            (x[:, :, 6] * friendly).sum(1) / 100,
            player[:, 5] / 100,
            player[:, 6] / 100,
            player[:, 7] / 5000,
            player[:, 8].clip(0, 30) / 30,
            player[:, 9:12],
            player[:, 13],
            player[:, 14] > 0,
        ]

    def geometry(x):
        delta = v["aim"] - eye(x)
        err = angle(gaze(x), delta)
        return np.c_[
            norm(delta) / 1200,
            np.exp(-norm(eye(x) - v["marker"]) / 500),
            err / 90,
            np.exp(-err / 10),
            err < 6,
            err < 15,
        ]

    def moves(x):
        dist, turn, speed = x.T
        return np.c_[dist / 64, dist > 20, dist < -20, turn / 45, turn > 10, turn < -10, speed / 250, speed < 50]

    pre, early, post = changes
    # No fitted probabilities enter these prefix models.
    base = np.c_[
        np.ones(len(i)),
        i < 5,
        v["known"],
        state(mid),
        geometry(pose[:, 2]),
        moves(early),
        v["peer_shot"],
        v["peer_hurt"],
        v["peer_dead"],
        v["hurt"],
        v["ready"],
        t["gun24"][src],
        t["step24"][src],
        t["loud"][src],
        t["steps"][src],
        t["arc"][src],
        t["error"][src] / 90,
        t["gap"][src] / 1500,
        lanes.mean(2),
        lanes.any(2),
        (lanes * alignment[:, None]).max(2),
    ]
    blocks = [base]
    forms = {"state": np.arange(base.shape[1])}

    def add(name, parent, arr):
        start = sum(m.shape[1] for m in blocks)
        forms[name] = np.r_[forms[parent], start : start + arr.shape[1]]
        blocks.append(arr)

    near = np.exp(-v["gap"] / 500)

    def pulse(h):
        w = h.reshape(len(i), -1)
        return np.c_[w, w * near[:, None], w * early[:, 0, None] / 64, w * early[:, 1, None] / 45]

    add("freeze", "state", pulse(signal))
    add("step", "state", pulse(signal[:, 0]))
    add("gun", "state", pulse(signal[:, 1]))
    add("prior", "state", pulse(old))
    add("peer", "state", pulse(other))
    add("motion", "freeze", moves(post))
    add("old_move", "freeze", moves(pre))
    add("wrong", "freeze", moves(alt))
    add("roster", "freeze", state(end))
    add("updated", "roster", np.c_[geometry(pose[:, 3]), v["early_shot"], v["early_hit"], screen(d, z, v)])
    add("active", "updated", moves(post))
    add("stale", "updated", moves(pre))
    add("alternate", "updated", moves(alt))

    def interactions(h):
        return np.c_[
            h * post[:, 0, None] / 64,
            h * post[:, 1, None] / 45,
            h * (post[:, 2, None] - early[:, 2, None]) / 250,
            h * (post[:, 0, None] > 20),
        ]

    add("full", "active", interactions(signal.any(2)))
    add("shifted", "active", interactions(old.any(2)))
    add("swap", "active", interactions(other.any(2)))
    corridor = exposure(d, v, pose, eye(end[b, peer]) - eye(mid[b, peer]), lanes)
    for key, feat in corridor.items():
        add(key, "active", feat)
    add("cue_arc", "actual", interactions(signal.any(2)))
    return np.column_stack(blocks), forms


def forecasts(d, t, z, u, pose, changes, outcomes):
    k = np.flatnonzero(u["eligible"])
    v = {name: value[k] for name, value in u.items()}
    x, forms = design(d, t, z, v, pose[k], [p[k] for p in changes])
    y = {label: arr[k] for label, arr in outcomes.items()}
    y["contact"] = np.minimum(v["hit"], v["dealt"]) < 999
    y["late"] = y["linked"] & (v["later"] > 32) & (v["shot"] > 16)
    target = np.column_stack(list(y.values())).astype(float)
    raw = fit(d, v["r"], x, target, forms)
    p = {key: dict(zip(y, vals.T, strict=True)) for key, vals in raw.items()}
    options = ("freeze", "motion", "updated", "active", "full", "actual")
    conditional_scores = conditional(d, v["r"], x, forms, target, y["contact"], options)
    for name, values in conditional_scores.items():
        p["gate_" + name] = {
            label: p[name]["contact"] * pred
            for label, pred in zip(y, values.T, strict=True)
            if label in ("linked", "trade_late", "lost", "hold", "late", "first_hit")
        }
    v["quiet"] = ~v["early_shot"] & ~v["early_hit"] & ~v["sight"]
    return v, y, p


def evaluate(d, v, y, p, rows):
    quiet = v["quiet"]
    ix = np.flatnonzero(quiet)
    first_ix = ix[first(v["r"][ix], v["clock"][ix], p["gate_full"]["linked"][ix])]
    scopes = dict(
        all=np.arange(len(quiet)),
        quiet=ix,
        first=first_ix,
        gun=np.flatnonzero(v["loud"]),
        steps=np.flatnonzero(v["steps"]),
    )
    pairs = [
        ("freeze", "state"),
        ("freeze", "peer"),
        ("freeze", "prior"),
        ("freeze", "gun"),
        ("freeze", "step"),
        ("motion", "freeze"),
        ("motion", "wrong"),
        ("motion", "old_move"),
        ("roster", "freeze"),
        ("updated", "roster"),
        ("active", "updated"),
        ("active", "stale"),
        ("active", "alternate"),
        ("full", "active"),
        ("full", "shifted"),
        ("full", "swap"),
        ("full", "freeze"),
        ("gate_full", "gate_freeze"),
        ("gate_full", "gate_updated"),
        ("gate_full", "gate_active"),
        ("actual", "active"),
        ("actual", "held"),
        ("actual", "counter"),
        ("actual", "reverse"),
        ("cue_arc", "actual"),
        ("gate_actual", "gate_active"),
        ("gate_actual", "gate_freeze"),
    ]
    for scope, k in scopes.items():
        boot = bootstrap(d, v["r"][k])
        for model, ref in pairs:
            if scope not in ("quiet", "all") and model not in ("motion", "active", "gate_full", "gate_actual"):
                continue
            for label in ("linked", "trade_late", "first_hit", "lost", "alive", "won", "late"):
                if label not in p[model]:
                    continue
                if scope not in ("quiet", "all") and label not in ("linked", "trade_late", "first_hit"):
                    continue
                a = (p[model][label][k] - y[label][k]) ** 2
                b = (p[ref][label][k] - y[label][k]) ** 2
                rows.append(
                    dict(
                        test="score",
                        scope=scope,
                        model=model,
                        ref=ref,
                        label=label,
                        n=len(k),
                        rate=y[label][k].mean(),
                        a=a.mean(),
                        b=b.mean(),
                        **boot(b - a),
                    )
                )
            if "trade_late" in p[model] and model in ("gate_full", "motion", "active", "gate_actual"):

                def loss(m, k=k):
                    delta = (p[m]["hold"][k] - p[m]["lost"][k]) - v["balance"][k]
                    return delta**2

                a = loss(model)
                b = loss(ref)
                rows.append(
                    dict(
                        test="score",
                        scope=scope,
                        model=model,
                        ref=ref,
                        label="net",
                        n=len(k),
                        a=a.mean(),
                        b=b.mean(),
                        **boot(b - a),
                    )
                )
    for scope, k in (("quiet", ix), ("all", scopes["all"])):
        for model in ("gate_freeze", "gate_full", "gate_actual"):
            for label, cut, delay in (
                ("linked", 0.35, "later"),
                ("late", 0.2, "later"),
                ("trade_late", 0.15, "trade_time"),
            ):
                s = p[model][label]
                use = k[s[k] >= cut]
                if len(use) < 10:
                    continue
                take = use[first(v["r"][use], v["clock"][use], s[use])]
                hits = take[y[label][take]]
                lead = v[delay][hits]
                if model == "gate_actual" and scope == "quiet":
                    for val in (True, False):
                        cand = take[(y[label][take] == val) & (v["later"][take] > 32) & (v["shot"][take] > 16)]
                        if not len(cand):
                            continue
                        ex = cand[np.argmax(s[cand])]
                        print(
                            label,
                            val,
                            v["index"][ex],
                            s[ex],
                            *[
                                v[key][ex]
                                for key in ("loud", "steps", "advance_post", "shot", "later", "trade_time", "won")
                            ],
                        )
                rows.append(
                    dict(
                        test="alert",
                        scope=scope,
                        model=model,
                        label=label,
                        n=len(take),
                        a=len(hits),
                        b=s[take].mean(),
                        rate=len(hits) / len(take),
                        cut=cut,
                        lead=np.median(lead) / 64 if len(lead) else np.nan,
                        half=(lead > 32).sum(),
                        second=(lead > 64).sum(),
                        **bootstrap(d, v["r"][take])(y[label][take] - s[take]),
                    )
                )


def bearing(z, u):
    """Reconstruct earliest anonymous cue's bearing. Audit rows only.

    Uses spectator information, never an input or matching feature
    for the player forecast. Compare a living non-emitting opponent
    at the same tick and assign one control once for each listener.
    """
    ev = np.load(OUT / "popfire-local.npz")["events"]
    ids, k, g = np.unique(u["e"], return_index=True, return_inverse=True)
    begin = np.searchsorted(g, np.arange(len(ids)))
    assert (g[:-1] <= g[1:]).all()
    r = u["r"][k]
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    offset = u["age"][k, None] + [-16, -8, 0]
    pose = z["x"][ids[:, None], z["off"].searchsorted(offset)]
    mark = np.full((len(g), 2, 10, 3), np.nan)
    options = np.zeros((len(g), 2, 10), bool)
    chosen = np.full((len(g), 2), -1)
    at = np.full((len(g), 2), 999)
    helpers = np.arange(10)
    for h in range(len(ids)):
        _, tick, who, _, gun, kind, _ = ev[lo[h] : hi[h]].T
        dt = tick - u["clock"][k[h]] + 16
        emit = (dt > 0) & (dt <= 16) & (who >= 0)
        for channel, type_mask in enumerate((kind == 3, (kind == 2) & (gun == 1))):
            valid = np.flatnonzero(emit & type_mask)
            if not len(valid):
                continue
            valid = valid[np.argsort(dt[valid], kind="stable")]
            src = who[valid]
            time = dt[valid]
            part = (time - 1) // 8
            t = ((time - part * 8) / 8)[:, None, None]
            foot = pose[h, :, :, :3]
            positions = (1 - t) * foot[part] + t * foot[part + 1]
            first = np.arange(len(src))
            actors = positions[first, src]
            ranges = np.linalg.norm(positions - actors[:, None], axis=2)
            close = (ranges <= ([1100, 2000][channel])) & (src[:, None] != helpers)
            roles = helpers[None, :] // 5 == src[:, None] // 5
            q = np.arange(begin[h], begin[h + 1] if h + 1 < len(ids) else len(g))
            for index in q:
                i = u["i"][index]
                eligible = close[:, i] & ~np.isin(part, part[close[:, i] & roles[:, i]])
                hit = np.flatnonzero(eligible)
                if not len(hit):
                    continue
                b = hit[0]
                at[index, channel] = time[b]
                chosen[index, channel] = src[b]
                mark[index, channel] = positions[b]
                options[index, channel] = (
                    (helpers // 5 != i // 5) & (pose[h, part[b], :, 5] > 0) & ~np.isin(helpers, src)
                )
    np.testing.assert_array_equal(chosen >= 0, np.c_[u["steps"], u["loud"]])
    return mark, options, chosen, at


def side_test(d, u, pose, rows, kind, ix, theta, target, radius):
    """Opposite-sided cue comparison, retrospective bearings only."""

    def wrap(v):
        return (v + 180) % 360 - 180

    yaws = pose[ix, :, 3]
    offset = wrap(theta - target)
    heading = wrap(yaws[:, 2] - target)
    prior = wrap(yaws[:, 1] - yaws[:, 0])
    early = wrap(yaws[:, 2] - yaws[:, 1])
    turn = wrap(yaws[:, 3] - yaws[:, 2])
    keep = (np.abs(offset) >= 15) & (np.abs(offset) <= 120) & (np.abs(heading) <= 70)
    code = d.groupby(["series", "map"]).ngroup().to_numpy()[u["r"][ix]]
    code = (2 * code + (u["i"][ix] < 5)) * 2 + u["known"][ix]
    l = np.flatnonzero(keep & (offset > 0))
    r = np.flatnonzero(keep & (offset < 0))
    a, b = np.where(code[l, None] == code[r])
    a, b = l[a], r[b]
    m = np.c_[
        heading / 25, np.abs(offset) / 45, np.log(radius) / 0.9, prior / 35, early / 35, u["initial_speed"][ix] / 170
    ]
    dist = norm(m[a] - m[b])
    used = set()
    pairs = []
    for h in np.argsort(dist, kind="stable"):
        if dist[h] > 2.5:
            break
        left, right = u["r"][ix[a[h]]], u["r"][ix[b[h]]]
        if left == right or left in used or right in used:
            continue
        pairs.append(h)
        used.update((left, right))
    if len(pairs) < 10:
        return
    x, y = a[pairs], b[pairs]
    boot = bootstrap(d, u["r"][ix[x]])
    for label, val in dict(
        error=heading,
        off=np.abs(offset),
        before=prior,
        early=early,
        turn=turn,
        shift=turn - prior,
        positive=turn >= 10,
        negative=turn <= -10,
    ).items():
        first0, second0 = val[x].astype(float), val[y].astype(float)
        rows.append(
            dict(
                test="side",
                scope=kind,
                label=label,
                n=len(x),
                a=first0.mean(),
                b=second0.mean(),
                **boot(first0 - second0),
            )
        )
        tight = (np.abs(heading[x] - heading[y]) <= 10) & (np.abs(prior[x] - prior[y]) <= 10)
        if tight.sum() >= 10:
            local = bootstrap(d, u["r"][ix[x[tight]]])
            rows.append(
                dict(
                    test="side",
                    scope=kind + "_tight",
                    label=label,
                    n=tight.sum(),
                    a=first0[tight].mean(),
                    b=second0[tight].mean(),
                    **local(first0[tight] - second0[tight]),
                )
            )


def direction(d, z, u, pose, rows):
    bins, options, who, at = bearing(z, u)
    _, _, killer, _ = events(d, z)
    _, _, middle, end = pose.transpose(1, 0, 2)
    for channel, kind in enumerate(("steps", "loud")):
        ix = np.flatnonzero((who[:, channel] >= 0) & u["through"])
        loc = bins[ix, channel, :, :2]
        aim0 = u["aim"][ix, :2]
        anchor = middle[ix, :2]
        origin = pose[ix, 1, :2]
        source = who[ix, channel]
        seq = np.arange(len(ix))

        def pick(m, seq=seq, source=source):
            return m[seq, source]

        def diff(a, b):
            return np.abs((a - b + 180) % 360 - 180)

        def yaw(delta):
            return np.rad2deg(np.arctan2(delta[..., 1], delta[..., 0]))

        theta = yaw(loc - anchor[:, None])
        target = yaw(aim0 - anchor)
        radius = np.linalg.norm(loc - anchor[:, None], axis=2).clip(min=1)
        side_test(d, u, pose, rows, kind, ix, pick(theta), target, pick(radius))
        offset = diff(theta, target[:, None])
        rows.append(dict(test="median", scope=kind, label="offset", n=len(ix), a=np.median(pick(offset))))
        initial = diff(theta, middle[ix, 3, None])
        before = diff(theta, pose[ix, 1, 3, None])
        old = diff(theta, pose[ix, 0, 3, None])
        then = diff(theta, end[ix, 3, None])
        separation = diff(theta, pick(theta)[:, None])

        def imbalance(x):
            return np.abs(x - pick(x)[:, None])

        radius_gap = imbalance(np.log(radius))
        cost = (
            (imbalance(initial) / 20) ** 2
            + (imbalance(offset) / 35) ** 2
            + (radius_gap / 0.6) ** 2
            + (imbalance(before) / 45) ** 2
        )
        allowed = options[ix, channel] & (separation >= 30)
        use = np.where(allowed, cost, np.inf)
        other = use.argmin(1)
        best = use[seq, other]
        prev = old - before
        now = initial - then
        delta = end[ix, :2] - anchor
        unit = (loc - anchor[:, None]) / radius[:, :, None]
        advance = (unit * delta[:, None]).sum(-1)
        advance0 = (unit * (origin - pose[ix, 0, :2])[:, None]).sum(-1)
        variables = dict(
            radius=radius,
            error=initial,
            marker=offset,
            early=before - initial,
            preturn=prev,
            turn=now,
            change=now - prev,
            rotate=now >= 10,
            advance=advance,
            approach=advance >= 20,
            shift=advance - advance0,
        )
        actual = source == killer[u["r"][ix], u["j"][ix]]
        aligned = (best <= 5) & (imbalance(offset)[seq, other] <= 10) & (imbalance(initial)[seq, other] <= 20)
        for scope, keep in dict(
            aligned=aligned,
            killer=actual & (best <= 4),
            different=~actual & (best <= 4),
            unknown=~u["known"][ix] & (best <= 4),
            raw=np.isfinite(best),
            balanced=best <= 4,
            tight=best <= 1.5,
            earlier=(best <= 4) & (at[ix, channel] <= 8),
            later=(best <= 4) & (at[ix, channel] > 8),
            silent=(best <= 4) & ~u["early_shot"][ix] & ~u["early_damage"][ix],
        ).items():
            if keep.sum() < 15:
                continue
            boot = bootstrap(d, u["r"][ix[keep]])
            for label, val in variables.items():
                a = pick(val)[keep].astype(float)
                b = val[seq, other][keep].astype(float)
                rows.append(
                    dict(
                        test="bearing",
                        scope=kind + "_" + scope,
                        label=label,
                        n=len(a),
                        a=a.mean(),
                        b=b.mean(),
                        **boot(a - b),
                    )
                )


def main():
    d, t, z, u, pose, c, y = sample()
    rows = []
    matched(d, t, u, c, rows)
    direction(d, z, u, pose, rows)
    v, truth, p = forecasts(d, t, z, u, pose, c, y)
    evaluate(d, v, truth, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "teakview.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
