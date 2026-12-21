"""Second-clock review 16 ticks after Cedar. Development only.

Retain every living helper and ongoing round with killer alive by
public death records. No earlier same-opponent exchange selects rows.
Exclude initial age 56 because age 72 is off the pose grid. Establish
all new features before labeling subsequent contact. Friendly telemetry
and public roster assumed. Proxy sight and sound do not identify actual
perception, communication or intent.

Src maps into Cedarviewlink. Peer is the other living helper nearest
the death marker at the initial clock, -1 absent. Wait to forecast 16
ticks (0.25 s). Delay fields now count from this updated decision,
999 absent. Labels end at original death+128 or round end. React is any
new gun discharge. Contact means any firearm HP against opponents in
either direction. Link requires that exchange with the original killer.
Trade requires killing that killer by firearm and living through that
tick. Survive adds living through the horizon. Lost means linked death
without a trade. Warning requires link after 32 ticks and no shot or
gun contact through 16. None of these definitions implies intent.

Blind keeps helpers with no sight estimate at five 8-tick samples
from initial-16 to initial+16 and no personal shot from initial-23
to initial+16. Signal adds a selected peer shooting or taking gun HP
between clocks. Revealed means initially blind with current sight.
Sight uses sampled walls, smokes, flash, nominal scope and field.
Anonymous pulses use player_sound steps within 1100 units, firearm
reports within 2000, discarding 8-tick bins containing friendly sources.
Positions at emission interpolate only through the new decision.

Held ridge fits exclude teams, tournament and map. Every refit uses the
same updated risk set and remaining targets. Freeze uses initial state
only. Original is the prior-clock Cedarviewlink fire model, included
as an unmatched stress test on its longer horizon. Now updates public
counts, inventory, injury, fire and current aim. Team adds friendly
event totals. Peer identifies events on nearest vs farthest helper.
View adds possible personal sights. Motion adds changes from the first
clock vs previous or cyclic peer movement. P adds cue interactions
with range, advance, turn and sight. Old uses the preceding 16 ticks.
Swap substitutes a living teammate when available. Lane adds access to
nine frozen samples around the deceased's last visible contact or gaze,
including linear future movement for 16 and 32 ticks ignoring collisions.
Lag substitutes pre-pause velocity, Back reverses it and Peer_path uses
another helper. Touch and Via decompose through any contact or link
respectively, using conditional training only and applying to every
held row. Resource tests expand the initial benchmark with team HP,
gear and armor, then update totals, public counts and plant status.

Positive gains favor model. First fixes highest Touch_lane link score
at first eligible blind clock per round. Alerts select the first
threshold crossing in that scope then highest probability. A is hits,
B mean prediction, lead median seconds on successes. Half and Second
count outcomes beyond 32 and 64 ticks. Early requires personal shots
and HP exchange both after 32 ticks. Matched compares distinct rounds
within series, map, side and initial death-marker knowledge, matching
initial ranges, movement, angles and held individual risks. Early in
that table compares first vs second 8-tick bins of the peer's shot.
Change subtracts prior turn incidence, shift subtracts prior advance
in 64-unit increments. Paired intervals resample series with fits
and matches fixed. Overlapping observations, exploratory contrasts.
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


def scene(d, t, z, r, e, age, poses):
    path = OUT / "ebonyview-scene-local.npz"
    if path.exists():
        with np.load(path) as data:
            np.testing.assert_array_equal(data["e"], e)
            return data["visible"], data["heard"], data["fire"], data["dmg"]
    k, b = np.indices((len(e), 2)).reshape(2, -1)
    xx = poses[k, b + 1]
    sec = (z["tick"][e[k]] + age[k] + 8 * (b + 1) - z["start"][e[k]]) / 64
    wall, smoke = rays(d.iloc[r[k]].reset_index(drop=True), xx, sec)
    side = np.arange(10) // 5
    visible = (
        frame(xx, xx[:, :, 10] > 0)[1] & wall & ~smoke & (xx[:, :, 14, None] <= 0) & (side[:, None] != side)
    ).reshape(len(e), 2, 10, 10)
    events0 = np.load(OUT / "popfire-local.npz")["events"]
    left, right = np.searchsorted(events0[:, 0], [r, r + 1])
    fire = np.full((len(e), 10), 999)
    dmg = np.full((len(e), 10, 10), 999)
    heard = np.zeros((len(e), 10, 2, 2), bool)
    slot = np.arange(10)
    for v, (lo, hi) in enumerate(zip(left, right, strict=True)):
        _, when, who, whom, gun, kind, hp = events0[lo:hi].T
        tick = when - z["tick"][e[v]] - age[v]
        later = (tick > 16) & (tick <= t[v] + 128)
        shot = (kind == 2) & (gun == 1) & (who >= 0)
        hit = later & (kind == 0) & (gun == 1) & (who >= 0) & (whom >= 0) & (who // 5 != whom // 5) & (hp > 0)
        np.minimum.at(fire[v], who[later & shot], tick[later & shot] - 16)
        np.minimum.at(dmg[v], (who[hit], whom[hit]), tick[hit] - 16)
        mask = (tick > 0) & (tick <= 16) & (shot | ((kind == 3) & (who >= 0)))
        if not mask.any():
            continue
        src = who[mask]
        b = (tick[mask] - 1) // 8
        frac = ((tick[mask] - b * 8) / 8)[:, None, None]
        pos = (1 - frac) * poses[v, b, :, :3] + frac * poses[v, b + 1, :, :3]
        dist = np.linalg.norm(pos - pos[np.arange(len(b)), src, None], axis=2)
        loud = shot[mask]
        in_range = (slot != src[:, None]) & (dist <= np.where(loud, 2000, 1100)[:, None])
        ally = side == src[:, None] // 5
        code = 4 * slot + 2 * loud[:, None] + b[:, None]
        heard[v] = (
            (np.bincount(code[in_range], minlength=40) > 0) & (np.bincount(code[in_range & ally], minlength=40) == 0)
        ).reshape(10, 2, 2)
    np.savez_compressed(path, e=e, visible=visible, heard=heard, fire=fire, dmg=dmg)
    return visible, heard, fire, dmg


def sample():
    d = development()[0]
    z = read()
    with np.load(OUT / "cedarviewlink-local.npz") as f:
        t = dict(f)
    ev, fall, killer, _ = events(d, z)
    del ev
    r, e, i, j, age, clock = [t[k] for k in ("r", "e", "i", "j", "age", "clock")]
    opponent = killer[r, j]
    eligible = (
        (age <= 48) & (z["remaining"][e] > age + 16) & (fall[r, i] > clock + 16) & (fall[r, opponent] > clock + 16)
    )
    src = np.flatnonzero(eligible)
    ids, start, a = np.unique(e[src], return_inverse=True, return_index=True)
    ix = src[start]
    pose = z["x"][ids[:, None], z["off"].searchsorted(age[ix, None] + [0, 8, 16])]
    assert (pose[a, :, i[src], 5] > 0).all()
    np.testing.assert_array_equal(pose[:, 2, :, 5] > 0, fall[r[ix]] > clock[ix, None] + 16)
    view, h, fire, dmg = scene(d, t["death"][ix] - clock[ix], z, r[ix], ids, age[ix], pose)
    g = np.searchsorted(e, e[src])[:, None] + np.arange(4)
    valid = (g < np.searchsorted(e, e[src], side="right")[:, None]) & (g != src[:, None])
    g = np.where(valid, g, src[:, None])
    peer = g[np.arange(len(g)), np.where(valid, t["gap"][g], np.inf).argmin(1)]
    has = peer != src
    u = {k: t[k][src] for k in ("r", "e", "i", "j", "death", "known", "aim", "marker")}
    u.update(
        src=src,
        peer=np.where(has, peer, -1),
        clock=clock[src] + 16,
        age=age[src] + 16,
        peer_shot=has & (t["fire"][peer] <= 16),
        peer_hurt=has & (t["incoming"][peer] <= 16),
        peer_dead=has & (t["selfdeath"][peer] <= 16),
    )
    q, o = i[src], opponent[src]
    cur = pose[a, 2, q]
    prior = pose[a, 0, q]
    past = z["x"][e[src], z["off"].searchsorted(age[src] - 16), q]
    blind = t["blind"][src] & ~view[a, :, q].any((1, 2)) & (t["fire"][src] > 16)
    u.update(
        blind=blind,
        seen=view[a, 1, q].any(1),
        steps=h[a, q, 0].any(1),
        loud=h[a, q, 1].any(1),
        ready=(cur[:, 8] > 0) & (cur[:, 9] == 0) & (cur[:, 14] <= 0),
        shot=t["fire"][src] <= 16,
        hurt=t["incoming"][src] <= 16,
        hp=cur[:, 5],
    )
    # Future labels. No lookups by the killer in the input design.
    u.update(
        fire=fire[a, q],
        incoming=dmg[a, :, q].min(1),
        outgoing=dmg[a, q].min(1),
        answer=dmg[a, q, o],
        from_killer=dmg[a, o, q],
    )
    for key in ("wait", "selfdeath"):
        u[key] = np.where(t[key][src] == 999, 999, t[key][src] - 16)
        assert (u[key] > 0).all()
    u["delay"] = np.minimum(u["answer"], u["from_killer"])
    u["exchange"] = np.minimum(u["incoming"], u["outgoing"])
    link = u["delay"] < 999
    trade = u["wait"] < 999
    dead = u["selfdeath"] < 999
    assert not (trade & ~link).any()
    y = dict(
        contact=u["exchange"] < 999,
        link=link,
        trade=trade,
        survive=trade & ~dead,
        lost=link & dead & ~trade,
        react=u["fire"] < 999,
        warning=link & (u["delay"] > 32) & (u["exchange"] > 16) & (u["fire"] > 16),
        won=t["won"][src],
        risk=dead,
    )
    u.update(y)
    return d, t, u, y, a, pose, view, h[a, q], prior, past, cur, g, valid


def design(t, u, a, pose, view, heard, prior, past, cur, g, valid):
    src = u["src"]
    i = u["i"]
    alt = np.where(a == np.roll(a, -1), np.arange(len(a)) + 1, np.searchsorted(a, a))
    row = np.arange(len(src))

    def norm(x):
        return np.linalg.norm(x, axis=1)

    def base(k):
        return np.c_[
            t["hp"][k] / 100,
            t["speed"][k] / 250,
            t["active"][k],
            t["ready"][k],
            t["flash"][k],
            t["quiet"][k],
            t["seen"][k],
            t["shared"][k],
            t["prior"][k],
            t["blind"][k],
            np.exp(-t["gap"][k] / 500),
            t["error"][k] / 180,
            np.exp(-t["error"][k] / 10),
            t["turn"][k] / 90,
            t["gain"][k] / 45,
            t["step24"][k],
            t["gun24"][k],
            t["steps"][k],
            t["loud"][k],
            t["arc"][k],
            t["arc16"][k],
            t["arc32"][k],
            t["wall"][k],
            t["forward"][k],
            t["support"][k],
        ]

    motion = eye(cur) - eye(prior)
    aim = u["aim"]
    dist = norm(aim - eye(cur))
    error = angle(gaze(cur), aim - eye(cur))
    u.update(speed=norm(motion) * 4, error=error, gap=norm(eye(cur) - u["marker"]))
    pre = np.maximum(0, u["peer"])
    has = u["peer"] >= 0
    frozen = np.c_[
        np.ones(len(i)),
        u["known"],
        i < 5,
        t["allies"][src],
        t["foes"][src],
        prior[:, 6] / 100,
        prior[:, 7] / 5000,
        prior[:, 8].clip(0, 30) / 30,
        prior[:, 9:12],
        base(src),
        has,
        base(pre)[:, [1, 2, 3, 6, 10, 11, 16, 20, 21]] * has[:, None],
    ]
    mat = [frozen]
    forms = {"freeze": np.arange(frozen.shape[1])}

    def add(name, parent, b):
        k = sum(m.shape[1] for m in mat)
        forms[name] = np.r_[forms[parent], k : k + b.shape[1]]
        mat.append(b)

    live = pose[a, 2, :, 5] > 0
    own = np.arange(10) // 5 == i[:, None] // 5
    side = (live & own).sum(1)
    range0 = np.exp(-u["gap"] / 500)
    now = np.c_[
        cur[:, 5] / 100,
        cur[:, 8].clip(0, 30) / 30,
        cur[:, 9:12],
        cur[:, 14] > 0,
        cur[:, 13],
        u["hurt"],
        u["shot"],
        u["ready"],
        side,
        (live & ~own).sum(1),
        range0,
        dist / 1500,
        error / 90,
        np.exp(-error / 10),
    ]
    add("now", "freeze", now)
    live0 = pose[a, 0, :, 5] > 0
    nfoe = (live & ~own).sum(1)
    u["stable"] = (live == live0).all(1)
    u["healthy"] = ((pose[a, 0, :, 5] == pose[a, 2, :, 5]) | ~own).all(1)

    # Only friendly attributes and public deaths enter updated rosters.
    def resources(b):
        f = pose[a, b]
        alive = (f[:, :, 5] > 0) & own
        return np.c_[
            (f[:, :, 5] * alive).sum(1) / 100, (f[:, :, 7] * alive).sum(1) / 5000, (f[:, :, 6] * alive).sum(1) / 100
        ]

    add("initial", "freeze", resources(0))
    add("roster", "initial", np.c_[side, nfoe, resources(2), cur[:, 13]])
    add("roster_full", "roster", now)
    peer_events = []
    for v in ("fire", "incoming", "selfdeath"):
        peer_events.append((t[v][g] <= 16) & valid)
    squad = np.column_stack([m.sum(1) for m in peer_events])
    add("team", "now", squad)

    def status(k):
        active = (t["fire"][k] <= 16) & has
        hit = (t["incoming"][k] <= 16) & has
        dead = (t["selfdeath"][k] <= 16) & has
        return np.c_[active, hit, dead, range0 * active, range0 * hit, range0 * dead]

    other = g[row, np.where(valid, t["gap"][g], -1).argmax(1)]
    add("peer", "team", status(pre))
    add("peer_wrong", "team", status(other))
    latest = view[a, 1, i]
    visible, _, parts = closest(pose[a, 2], latest, i)
    old = view[a, 0, i]
    appeared = (latest & ~old).any(1)
    shared = (view[a, 1] & latest[:, None, :] & own[:, :, None]).any(2).sum(1) > 1
    u.update(appeared=appeared, shared=shared)
    visible_now = np.c_[
        parts, appeared, old.any(1), shared, parts[:, 3] * u["ready"], u["seen"] * u["shot"], (visible >= 0) * u["hurt"]
    ]
    add("view", "peer", visible_now)

    def shift(p, q):
        v = eye(q) - eye(p)
        delta = angle(gaze(p), aim - eye(p)) - angle(gaze(q), aim - eye(p))
        advance = norm(aim - eye(p)) - norm(aim - eye(q))
        return np.c_[
            delta / 45,
            delta > 10,
            delta < -10,
            advance / 64,
            advance > 20,
            advance < -20,
            norm(v) / 64,
            angle(gaze(p), gaze(q)) / 90,
            range0 * delta / 45,
            range0 * advance / 64,
        ]

    moves = shift(prior, cur)
    stale = shift(past, prior)
    u["turn"] = moves[:, 0] * 45
    u["advance"] = moves[:, 3] * 64
    add("motion", "view", moves)
    add("stale", "view", stale)
    add("wrong", "view", moves[alt])
    with np.load(OUT / "cedarview-cues-local.npz") as f:
        gg = np.searchsorted(f["e"], u["e"])
        np.testing.assert_array_equal(f["e"][gg], u["e"])
        lag = f["heard"][gg, i, :2, :2][:, :, ::-1]

    def signal(v):
        value = v.reshape(len(src), 4)
        return np.c_[
            value,
            value * range0[:, None],
            value * moves[:, 3, None],
            value * moves[:, 0, None],
            value * u["seen"][:, None],
        ]

    add("p", "motion", signal(heard))
    add("old", "motion", signal(lag))
    add("swap", "motion", signal(heard[alt]))
    add("flags", "motion", heard.reshape(len(src), 4))

    def interactions(raw):
        return np.c_[
            raw, raw * range0[:, None], raw * moves[:, 3, None], raw * moves[:, 0, None], raw * u["seen"][:, None]
        ]

    for key, sound, base in (("step", heard[:, 0], lag[:, 0]), ("gun", heard[:, 1], lag[:, 1])):
        add(key, "motion", interactions(sound))
        add(key + "_lag", "motion", interactions(base))
        add(key + "_peer", "motion", interactions(sound[alt]))
    return np.column_stack(mat), forms


def projected(d, u, a, pose, prior, past, cur):
    """Same nine static corridors as Cedarviewlink at the second clock."""
    from pathlib import Path

    from sight16 import TriangleMesh, clear, rtcore_scene
    from zephyrview16 import unit

    path = OUT / "ebonyview-rays-local.npz"
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(u["src"], z["src"])
            return z["lanes"], z["angle"]
    marker = u["marker"]
    direction = unit(u["aim"] - marker)
    side = unit(np.c_[-direction[:, 1], direction[:, 0], np.zeros(len(a))])
    angles = np.deg2rad([-12, 0, 12])
    beam = direction[:, None] * np.cos(angles)[None, :, None] + side[:, None] * np.sin(angles)[None, :, None]
    radius = np.linalg.norm(u["aim"] - marker, axis=1).clip(180, 1500)
    end = (
        marker[:, None, None, :]
        + beam[:, :, None] * radius[:, None, None, None] * np.asarray([0.5, 1, 1.5])[None, None, :, None]
    ).reshape(len(a), 9, 3)
    alt = np.where(a == np.roll(a, -1), np.arange(len(a)) + 1, np.searchsorted(a, a))
    now = eye(cur)
    delta = 2 * (now - eye(pose[a, 1, u["i"]]))
    lag = eye(prior) - eye(past)
    lag[:, 2] = 0
    delta[:, 2] = 0
    locations = np.stack(
        [
            now,
            now + delta,
            now + 2 * delta,
            now - delta,
            now - 2 * delta,
            now + lag,
            now + 2 * lag,
            now + delta[alt],
            now + 2 * delta[alt],
        ],
        1,
    )
    theta = angle(np.repeat(gaze(cur), 9, axis=0), (end - now[:, None]).reshape(-1, 3)).reshape(len(a), 9)
    lanes = np.zeros((len(a), 9, 9), bool)
    for name, k in d.iloc[u["r"]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene0 = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene0, tri)
        goal = end[k].reshape(-1, 3)
        visible = clear(scene0, np.repeat(marker[k], 9, axis=0), goal)
        for b in range(9):
            lanes[k, b] = (visible & clear(scene0, np.repeat(locations[k, b], 9, axis=0), goal)).reshape(-1, 9)
        del mesh, scene0, tri
    np.savez_compressed(path, src=u["src"], angle=theta, lanes=lanes)
    return lanes, theta


def extend(d, t, u, mat, forms, a, pose, prior, past, cur):
    lane, theta = projected(d, u, a, pose, prior, past, cur)
    old = t["arc"][u["src"]]
    aligned = np.exp(-theta / 12)
    u["arc"] = lane[:, 0].mean(1)
    u["arc16"] = lane[:, 1].mean(1)
    u["opened"] = (old == 0) & (u["arc"] > 0)
    u["projected"] = (u["arc"] == 0) & (u["arc16"] > 0)

    def field(k):
        v = lane[:, k]
        return np.c_[
            v.mean(1),
            v.any(1),
            (aligned * v).max(1),
            v.mean(1) * u["ready"],
            v.mean(1) * u["known"],
            v.any(1) * u["peer_shot"],
            v.any(1) * u["seen"],
        ]

    pieces = [mat]

    def add(key, parent, vals):
        k = sum(v.shape[1] for v in pieces)
        forms[key] = np.r_[forms[parent], k : k + vals.shape[1]]
        pieces.append(vals)

    add("arc", "p", field(0))
    for name, b in (("lane", 1), ("back", 3), ("lag", 5), ("peer_path", 7)):
        add(name, "arc", np.c_[field(b), field(b + 1)])
    for key in ("motion", "step", "gun", "old", "swap", "flags"):
        add("lane_" + key, key, np.c_[field(0), field(1), field(2)])
    # Same pre and current-side resources in the full win comparator.
    add("updated", "lane", pieces[0][:, forms["roster"][len(forms["freeze"]) :]])
    return np.column_stack(pieces), forms


def solve():
    d, t, u, y, a, pose, view, h, prior, past, cur, g, valid = sample()
    mat, forms = design(t, u, a, pose, view, h, prior, past, cur, g, valid)
    mat, forms = extend(d, t, u, mat, forms, a, pose, prior, past, cur)
    targets = np.column_stack(list(y.values())).astype(float)
    raw = fit(d, u["r"], mat, targets, forms)
    p = {k: dict(zip(y, v.T, strict=True)) for k, v in raw.items()}
    for name, flag, base, keys in [
        ("touch", "contact", "contact", ["link", "trade", "survive", "lost", "warning"]),
        ("via", "link", "link", ["trade", "survive", "lost", "warning"]),
    ]:
        cond = conditional(d, u["r"], mat, forms, targets, u[flag], ["p", "freeze", "lane"])
        for spec, values in cond.items():
            prefix = name if spec == "p" else name + "_" + spec
            p[prefix] = {k: v * p[spec][base] for k, v in zip(y, values.T, strict=True) if k in keys}
    p["original"] = {k: t["fire_" + k][u["src"]] for k in ("link", "lost")}
    for name in ("p", "freeze", "motion", "view", "touch", "via", "lane", "touch_lane", "via_lane"):
        u.update({name + "_" + k: v for k, v in p[name].items()})
    np.savez_compressed(OUT / "ebonyview-local.npz", **u)
    return d, t, u, y, p


def measures(d, t, u, y, p, rows):
    signal = u["peer_shot"] | u["peer_hurt"]
    b = u["blind"]
    ix = np.flatnonzero(b)
    first_ix = ix[first(u["r"][ix], u["clock"][ix], p["touch_lane"]["link"][ix])]
    scopes = dict(
        all=np.arange(len(b)),
        blind=ix,
        first=first_ix,
        signal=np.flatnonzero(signal & b),
        revealed=np.flatnonzero(u["seen"] & t["blind"][u["src"]]),
    )
    comparisons = [
        ("p", "freeze"),
        ("now", "freeze"),
        ("team", "now"),
        ("peer", "team"),
        ("peer", "peer_wrong"),
        ("view", "peer"),
        ("motion", "view"),
        ("motion", "stale"),
        ("motion", "wrong"),
        ("p", "motion"),
        ("p", "swap"),
        ("p", "old"),
        ("step", "motion"),
        ("gun", "motion"),
        ("step", "step_lag"),
        ("step", "step_peer"),
        ("gun", "gun_lag"),
        ("gun", "gun_peer"),
        ("lane", "lane_step"),
        ("lane", "lane_gun"),
        ("lane", "lane_flags"),
        ("lane", "lane_motion"),
        ("lane", "lane_old"),
        ("lane", "lane_swap"),
        ("touch_lane", "original"),
        ("lane", "p"),
        ("lane", "arc"),
        ("lane", "back"),
        ("lane", "lag"),
        ("lane", "peer_path"),
        ("lane", "freeze"),
        ("touch_lane", "lane"),
        ("touch_lane", "touch_freeze"),
        ("touch_lane", "touch"),
        ("via_lane", "via_freeze"),
        ("via_lane", "via"),
        ("via_lane", "touch_lane"),
    ]
    for scope, k in scopes.items():
        boot = bootstrap(d, u["r"][k])
        for model, ref in comparisons:
            if scope in ("first", "signal", "revealed") and ref not in (
                "freeze",
                "touch_freeze",
                "via_freeze",
                "p",
                "motion",
                "wrong",
                "old",
                "swap",
            ):
                continue
            for label in ("link", "trade", "warning", "lost", "react", "won"):
                if ref in (
                    "step_lag",
                    "step_peer",
                    "gun_lag",
                    "gun_peer",
                    "lane_flags",
                    "lane_step",
                    "lane_gun",
                    "lane_motion",
                    "lane_old",
                    "lane_swap",
                ) and label not in ("link", "trade", "react"):
                    continue
                if label not in p[model] or label not in p[ref]:
                    continue
                if label == "won" and model not in ("p", "lane", "team"):
                    continue
                a = (p[model][label][k] - y[label][k]) ** 2
                b0 = (p[ref][label][k] - y[label][k]) ** 2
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
                        b=b0.mean(),
                        **boot(b0 - a),
                    )
                )


def alerts(d, u, y, p, rows):
    for scope, mask in dict(
        all=u["src"] >= 0, blind=u["blind"], peer=u["blind"] & u["peer_shot"], hurt=u["blind"] & u["peer_hurt"]
    ).items():
        for key, delay, cut, models in [
            ("link", "delay", 0.4, ("freeze", "p", "touch", "touch_lane", "touch_freeze")),
            ("warning", "delay", 0.2, ("p", "via", "via_lane", "touch_lane")),
            ("trade", "wait", 0.2, ("p", "via", "via_lane", "via_freeze")),
            ("lost", "selfdeath", 0.15, ("via_lane", "via")),
            ("react", "fire", 0.5, ("freeze", "p", "lane")),
        ]:
            for model in models:
                estimate = p[model][key]
                ix = np.flatnonzero(mask & (estimate >= cut))
                if len(ix) < 12:
                    continue
                k = ix[first(u["r"][ix], u["clock"][ix], estimate[ix])]
                h = k[y[key][k]]
                lag = u[delay][h]
                rows.append(
                    dict(
                        test="alert",
                        scope=scope,
                        model=model,
                        label=key,
                        n=len(k),
                        cut=cut,
                        a=len(h),
                        b=estimate[k].mean(),
                        rate=len(h) / len(k),
                        half=(lag > 32).sum(),
                        second=(lag > 64).sum(),
                        lead=np.median(lag) / 64 if len(lag) else np.nan,
                        early=(np.minimum(u["fire"][h], u["exchange"][h]) > 32).sum(),
                        won=u["won"][k].mean(),
                        **bootstrap(d, u["r"][k])(y[key][k] - estimate[k]),
                    )
                )


def reaction(d, t, u, p, rows):
    # Matched observational audit. Did the nearest initial helper
    # fire during this interval? Contrast early vs late shots.
    v = u["src"]
    other = np.maximum(u["peer"], 0)
    delay = t["fire"][other]
    base = t["blind"][v] & (u["peer"] >= 0)
    group = d.groupby(["series", "map"]).ngroup().to_numpy()[u["r"]]
    code = (group * 2 + (u["i"] < 5)) * 2 + t["known"][v]
    z = read()
    first_pose = z["x"][u["e"], z["off"].searchsorted(u["age"] - 32), u["i"]]
    old_pose = z["x"][u["e"], z["off"].searchsorted(u["age"] - 16), u["i"]]
    previous = angle(gaze(first_pose), u["aim"] - eye(first_pose)) - angle(gaze(old_pose), u["aim"] - eye(first_pose))
    prior = np.linalg.norm(u["aim"] - eye(first_pose), axis=1) - np.linalg.norm(u["aim"] - eye(old_pose), axis=1)
    cov = np.c_[
        t["speed"][v] / 120,
        t["gap"][v] / 450,
        t["gap"][other] / 450,
        t["fire_link"][v] / 0.23,
        t["fire_link"][other] / 0.3,
        t["error"][v] / 55,
        previous / 60,
    ]
    fields = dict(
        turn=u["turn"] >= 10,
        preturn=previous >= 10,
        change=(u["turn"] >= 10).astype(float) - (previous >= 10),
        approach=u["advance"] > 20,
        pre=prior > 20,
        shift=(u["advance"] - prior) / 64,
        opened=u["opened"],
        revealed=u["seen"],
        shot=u["shot"],
        react=u["react"],
        trade=u["trade"],
        link=u["link"],
        prior_risk=t["fire_link"][v],
        residual=u["link"] - p["touch_freeze"]["link"],
        won=u["won"],
        gap=t["gap"][v],
    )
    for name, valid, on in [
        ("shot", base, u["peer_shot"]),
        ("early", base & u["peer_shot"], delay <= 8),
        ("hit", base, u["peer_hurt"]),
        ("gun", base, u["loud"]),
        ("step", base, u["steps"]),
        ("open", u["blind"] & (t["arc"][v] == 0), u["opened"]),
    ]:
        a = np.flatnonzero(valid & on)
        b = np.flatnonzero(valid & ~on)
        # Generate within-stratum candidate pairs instead of dense N².
        targets = pd.DataFrame(dict(i=a, g=code[a])).merge(pd.DataFrame(dict(j=b, g=code[b])), on="g")
        left = targets.i.to_numpy()
        right = targets.j.to_numpy()
        dist = np.linalg.norm(cov[left] - cov[right], axis=1)
        taken = set()
        choose = []
        for j in np.argsort(dist, kind="stable"):
            if dist[j] > 2:
                break
            ra, rb = u["r"][left[j]], u["r"][right[j]]
            if ra == rb or ra in taken or rb in taken:
                continue
            choose.append(j)
            taken.update((ra, rb))
        if len(choose) < 10:
            continue
        lft, rgt = left[choose], right[choose]
        boot = bootstrap(d, u["r"][lft])
        for label, val in fields.items():
            x0, x1 = val[lft].astype(float), val[rgt].astype(float)
            rows.append(
                dict(test="matched", scope=name, label=label, n=len(lft), a=x0.mean(), b=x1.mean(), **boot(x0 - x1))
            )


def victory(d, u, p, rows):
    signal = u["blind"] & (u["peer_shot"] | u["peer_hurt"])
    for desc, mask in dict(
        blind=u["blind"],
        signal=signal,
        stable=signal & u["stable"],
        healthy=signal & u["stable"] & u["healthy"],
        changed=signal & ~u["stable"],
        nonsignal=u["blind"] & ~signal,
    ).items():
        k = np.flatnonzero(mask)
        boot = bootstrap(d, u["r"][k])
        for model, ref in [
            ("initial", "freeze"),
            ("roster", "initial"),
            ("updated", "roster"),
            ("updated", "initial"),
            ("lane", "freeze"),
        ]:
            for label in ("won", "link"):
                a = (p[model][label][k] - u[label][k]) ** 2
                b = (p[ref][label][k] - u[label][k]) ** 2
                rows.append(
                    dict(
                        test="resource",
                        scope=desc,
                        model=model,
                        ref=ref,
                        label=label,
                        n=len(k),
                        rate=u[label][k].mean(),
                        a=a.mean(),
                        b=b.mean(),
                        **boot(b - a),
                    )
                )


def main():
    d, t, u, y, p = solve()
    rows = []
    measures(d, t, u, y, p, rows)
    alerts(d, u, y, p, rows)
    victory(d, u, p, rows)
    reaction(d, t, u, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "ebonyview.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
