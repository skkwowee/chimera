"""Revisit the same Rowan post-kill encounters after 16 and 32 ticks.

Landmarks round DOWN eight ticks only where the injury grid lacks a
sample. Use only continuing rounds with shooter and opponents alive,
and a pose matching the public roster. All outcomes end at the original
Rowan clock +128 or end of round. Hit and Deal are new opposing gun HP
damage, Back is death to a living opponent's gun. Late is first new hit
more than 32 ticks after the update. Safe means dealing gun damage
without receiving any or dying in that interval. Clock delays 999 absent.

Base drops the injury age from Rowan full and refits on exactly the same surviving risk set and time
horizon as the updates. Motion adds personal travel and rotation. Events
adds HP, weapon, firing, friendly telemetry, public deaths. Open probes
static map geometry at the updated location. Sight uses potential views
with field of view, walls, smoke and flash checks. Sound uses anonymous
gun or step events after the Rowan landmark, removing bins with friendly
emitters. Peer substitutes the closest ally at Rowan (self fallback).
All models hold out teams, map and event. No hidden opponent locations or
identities enter player predictors. No assumption of actual perception.

Break means static torso line to frozen prior personal contact lost,
preference to current estimated contact then last sight of kill victim.
It does not imply the area became safe. Advance measures travel along
original gaze. Comparisons of actions and residuals are observational.
Brier gains favor model over ref, intervals resample series with predictions
fixed. First alerts per round and shift, A hits, B mean probability, gain
observed minus forecast. Lead seconds median on hits. Half and Second count hits over 32 and
64 ticks. Phase factors P(no early hit) times later conditional hit risk,
P(hit) times conditional Back, or P(deal) times conditional Safe. Only
training data are subset to fit the conditional part. Initial is frozen
phase. Dealt HP is retrospective only, kept out of predictors.

Watch is an exploratory player rule. Another opponent was potentially
visible at Rowan, with a clear static line to the torso of the contact
nearest the crosshair. No current visible enemy, no rival death on the
public kill feed in between. Maintain means the same static line to
that frozen point remains clear; Broken means it no longer is. Rule
rows report first per round in each separate group, B mean Gate
forecast if applicable, interval on raw frequency. Gate adds a Watch
by line interaction to P; Roster adds Watch alone. Mirror uses opposite
displacement, Lag extends pre-Rowan motion. Line rows compare broken
to maintained. Live and Unseen use actual survival of the prior rival
only for a separate audit. Same counts whether the prior rival is among
the first damage sources, ties included. No inference about communication,
perception or counterfactual effects. Matched compares Watch episodes
with same personal gunfire flag, initial range within 500 units and
similar resources and context, optionally balancing updated movement.
Greedy closest pairs without reusing rounds. All contrasts exploratory.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from arborview16 import contrast
from bayview16 import fit
from cedarview16 import closest, first
from history16 import OUT
from perception16 import frame
from recoverfield16 import rays
from rotateroute16 import bootstrap
from rowanview16 import base, design, sounds
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import angle, eye, gaze, torso


def landmarks(z, t, fall):
    results = []
    for shift in (16, 32):
        age = t["age"] + shift
        h = z["off"].searchsorted(age, side="right") - 1
        dt = z["off"][h] - t["age"]
        assert np.isin(dt, [shift, shift - 8]).all()
        clock = t["clock"] + dt
        pose = z["x"][t["e"], h]
        live = fall[t["r"]] > clock[:, None]
        friendly = t["i"][:, None] // 5 == np.arange(10) // 5
        current = z["remaining"][t["e"]] > z["off"][h]
        usable = current & live[np.arange(len(h)), t["i"]] & (live & ~friendly).any(1)
        keep = usable & (live == (pose[:, :, 5] > 0)).all(1)
        print(shift, len(dt), usable.sum(), keep.sum(), flush=True)
        results.append(
            dict(
                row=np.flatnonzero(keep),
                shift=np.full(keep.sum(), shift),
                dt=dt[keep],
                clock=clock[keep],
                age=z["off"][h[keep]],
            )
        )
    u = {k: np.concatenate([q[k] for q in results]) for k in results[0]}
    u.update({k: t[k][u["row"]] for k in ("r", "e", "i", "j", "tick", "death", "trade")})
    return u


def vision(d, z, t, x, v, u, now):
    path = OUT / "lindenview-rays-local.npz"
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(f["e"], u["e"])
            np.testing.assert_array_equal(f["clock"], u["clock"])
            return f["mask"], f["field"], f["line"], f["other"]
    row, i, j, r = u["row"], u["i"], u["j"], u["r"]
    a = np.arange(len(i))
    sky = d.iloc[r].reset_index(drop=True)
    wall, smoke = rays(sky, now, (u["clock"] - z["start"][u["e"]]) / 64)
    live = now[:, :, 5] > 0
    enemy = i[:, None] // 5 != np.arange(10) // 5
    mask = (frame(now, now[:, :, 10] > 0)[1] & wall & ~smoke)[a, i] & enemy & live & (now[a, i, 14, None] <= 0)
    previous = x[row, 2, i]
    current = now[a, i]
    view = v[row, 2, i]
    chosen, contact, _ = closest(x[row, 2], view, i)
    prior = v[row, 3, i, j]
    use = prior & (chosen < 0)
    contact[use] = x[row[use], 3, j[use]]
    original = eye(previous)
    marker = torso(contact)
    anchor = (chosen >= 0) | prior
    marker[~anchor] = original[~anchor] + 600 * gaze(previous[~anchor])
    loc = eye(current)
    theta = np.arange(16) * np.pi / 8 + np.deg2rad(previous[:, 3, None])
    dirs = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=-1)
    line = np.zeros((len(i), 4), bool)
    field = np.zeros((len(i), 16, 3), bool)
    for name, k in sky.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        origin = original[k]
        delta = loc[k] - origin
        last = origin - eye(x[row[k], 1, i[k]])
        for b, start in enumerate([origin, loc[k], origin - delta, origin + last * u["dt"][k, None] / 8]):
            line[k, b] = clear(scene, start, marker[k]) & anchor[k]
        src = np.repeat(loc[k], 16, axis=0)
        for b, length in enumerate((125, 350, 700)):
            field[k, :, b] = clear(scene, src, src + dirs[k].reshape(-1, 3) * length).reshape(len(k), 16)
        del mesh, scene, tri
    other = chosen >= 0
    np.savez_compressed(path, e=u["e"], clock=u["clock"], mask=mask, field=field, line=line, other=other)
    return mask, field, line, other


def events(z, ev, t, u):
    r, row, i = u["r"], u["row"], u["i"]
    a = np.arange(len(r))
    log = ev[
        (ev[:, 2] >= 0)
        & (
            (ev[:, 5] == 3)
            | (
                (ev[:, 4] == 1)
                & (
                    (ev[:, 5] == 2)
                    | ((ev[:, 5] == 0) & (ev[:, 3] >= 0) & (ev[:, 6] > 0) & (ev[:, 2] // 5 != ev[:, 3] // 5))
                )
            )
        )
    ]
    start, end = np.searchsorted(log[:, 0], [r, r + 1])
    n = end - start
    b = np.repeat(a, n)
    rec = log[np.repeat(start - n.cumsum() + n, n) + np.arange(len(b))]
    dt = rec[:, 1] - u["clock"][b]
    valid = (dt > -u["dt"][b]) & (dt <= 128 - u["dt"][b])
    dt, b, rec = dt[valid], b[valid], rec[valid]
    src, victim, kind = rec[:, 2], rec[:, 3], rec[:, 5]
    before = dt <= 0
    own = src == i[b]
    ally = (src // 5 == i[b] // 5) & ~own
    gun = kind == 2
    hp = kind == 0

    def count(mask):
        return np.bincount(b[mask], minlength=len(a))

    def next_event(mask):
        out = np.full(len(r), 999)
        use = (~before) & mask
        np.minimum.at(out, b[use], dt[use])
        return out

    u.update(incoming=next_event(hp & (victim == i[b])), outgoing=next_event(hp & own), fire=next_event(gun & own))
    u.update(
        damage=count(hp & before & (victim == i[b])) > 0,
        dealt=count(hp & before & own) > 0,
        shot=count(gun & before & own) > 0,
        ally_shot=count(gun & before & ally) > 0,
    )
    activity = np.c_[
        count(gun & own & before),
        count(gun & ally & before),
        count(hp & before & (victim // 5 == i[b] // 5)),
        count((kind == 3) & own & before),
    ]
    m = before & ~hp
    b, dt, src, gun = b[m], dt[m], src[m], gun[m]
    stamp = u["age"][b] + dt
    hi = z["off"].searchsorted(stamp)
    lo = hi - 1
    assert (z["off"][hi] <= u["age"][b]).all()
    ratio = ((stamp - z["off"][lo]) / (z["off"][hi] - z["off"][lo]))[:, None]

    def pos(w):
        return (1 - ratio) * z["x"][u["e"][b], lo, w, :3] + ratio * z["x"][u["e"][b], hi, w, :3]

    location = pos(src)

    def cue(slot):
        same = src // 5 == slot[b] // 5
        dist = np.linalg.norm(location - pos(slot[b]), axis=1)

        def pulse(shot, radius, window):
            mask = (src != slot[b]) & (dist <= radius) & (gun == shot) & window
            return (count(mask) > 0) & (count(mask & same) == 0)

        return np.column_stack(
            [
                pulse(shot, radius, seg)
                for seg in (dt >= -7, dt < -7)
                for shot, radius in [(False, 700), (False, 1100), (True, 2000)]
            ]
        )

    sound = cue(i)
    u.update(close=sound[:, 0], steps=sound[:, 1], loud=sound[:, 2])
    return activity, sound, cue(t["nearest"][row])


def design_update(t, x, u, now, mask, field, line, other, activity, sound, peer, frozen):
    i, row, dt = u["i"], u["row"], u["dt"]
    a = np.arange(len(i))
    actor = now[a, i]
    start = x[row, 2, i]
    past = x[row, 1, i]
    step = actor[:, :3] - start[:, :3]
    facing = gaze(start)
    forward = (step * facing).sum(1)
    lateral = step[:, 1] * facing[:, 0] - step[:, 0] * facing[:, 1]
    current_speed = np.linalg.norm(step[:, :2], axis=1) * 64 / dt
    rotation = angle(facing, gaze(actor))
    prior_step = start[:, :3] - past[:, :3]
    old_speed = t["speed"][row]
    open_now = field[:, :, 2].mean(1)
    prior_open = t["open"][row]
    seen = mask.any(1)
    broken = line[:, 0] & ~line[:, 1]
    turned = rotation > 25
    ready = (actor[:, 8] > 0) & (actor[:, 9] == 0) & (actor[:, 14] <= 0)
    u.update(
        hp=actor[:, 5],
        speed=current_speed,
        turn=rotation,
        open=open_now,
        seen=seen,
        ready=ready,
        advance=forward,
        sideways=np.abs(lateral),
        has_line=line[:, 0],
        break_line=broken,
        reverse=line[:, 0] & ~line[:, 2],
        projected=line[:, 0] & ~line[:, 3],
        other=other,
        old_open=prior_open,
        old_seen=t["seen"][row],
        old_speed=old_speed,
    )
    f = np.c_[frozen[row], dt / 32]
    forms = {"base": np.arange(f.shape[1])}
    mats = [f]

    def add(key, parent, extra):
        l = sum(m.shape[1] for m in mats)
        forms[key] = np.r_[forms[parent], l : l + extra.shape[1]]
        mats.append(extra)

    motion = np.c_[
        current_speed / 250,
        (current_speed < 40),
        (current_speed >= 150),
        forward / 60,
        forward < -20,
        forward > 20,
        np.abs(lateral) / 60,
        step[:, 2] / 45,
        rotation / 90,
        turned,
        rotation > 60,
        np.linalg.norm(step[:, :2] - prior_step[:, :2] * dt[:, None] / 8, axis=1) / 60,
        ((prior_step * step).sum(1) < 0) & (old_speed > 60),
        ((step * gaze(actor)).sum(1)) / 60,
    ]
    live = now[:, :, 5] > 0
    side = np.arange(10) // 5 == i[:, None] // 5
    allies = live & side & (np.arange(10) != i[:, None])
    range_now = np.linalg.norm(now[:, :, :3] - actor[:, None, :3], axis=2)
    u.update(allies=allies.sum(1) + 1, foes=(live & ~side).sum(1))
    health = np.c_[
        actor[:, 5:8] / [100, 100, 5000],
        actor[:, 8].clip(max=30) / 30,
        actor[:, 9:12],
        ready,
        actor[:, 14] > 0,
        u["allies"],
        u["foes"],
        u["damage"],
        u["shot"],
        u["ally_shot"],
        (now[:, :, 5] * allies).sum(1) / 100,
        (np.exp(-range_now / 500) * allies).sum(1),
        activity,
    ]
    _, _, attrs = closest(now, mask, i)
    vision_now = np.c_[
        attrs, seen, seen & ready, seen & u["shot"], seen & u["damage"], seen & ~t["seen"][row], t["seen"][row] & ~seen
    ]
    geometry = np.c_[
        field.mean(1),
        field[:, [15, 0, 1]].mean(1),
        field[:, 6:11].mean(1),
        open_now - prior_open,
        open_now < prior_open,
        open_now > prior_open,
        other,
        line[:, 0],
    ]

    def interactions(b):
        return np.c_[b, b & u["shot"][:, None], b & ~seen[:, None], b & u["damage"][:, None]]

    def break_cover(block):
        return np.c_[block, block & other, block & u["shot"], block & u["damage"], block & ~seen]

    add("motion", "base", motion)
    add("events", "base", health)
    add("active", "events", motion)
    add("sight", "active", vision_now)
    add("open", "sight", geometry)
    add("cover", "open", break_cover(broken))
    add("reverse", "open", break_cover(u["reverse"]))
    add("projected", "open", break_cover(u["projected"]))
    add("p", "cover", interactions(sound))
    add("peer", "cover", interactions(peer))
    add("gun", "cover", interactions(sound[:, [2, 5]]))
    add("step", "cover", interactions(sound[:, [0, 1, 3, 4]]))
    add("no_move", "events", np.c_[vision_now, interactions(sound)])
    stable = u["foes"] == t["foes"][row]
    watch = other & line[:, 0] & ~seen & stable
    u["watch"] = watch
    u["exposed"] = watch & ~broken

    def gate(control):
        return np.c_[watch, watch & ~control, watch & control]

    add("gate", "p", gate(broken))
    add("mirror", "p", gate(u["reverse"]))
    add("lag", "p", gate(u["projected"]))
    add("roster", "p", watch[:, None])
    return np.column_stack(mats), forms


def staged(d, u, y, p, matrix, models, rows):
    # Predict the joint event by conditioning only in TRAINING. Retain
    # cases with early hits, or no shot/contact, among every test row.
    from exactbridge16 import partners

    r = u["r"]
    for shift in (16, 32):
        k = np.flatnonzero(u["shift"] == shift)
        group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r[k]]
        _, ix, code = np.unique(group, return_index=True, return_inverse=True)
        splits = list(partners(d, r[k[ix]], 0, "both", True))
        boot = bootstrap(d, r[k])
        for label, eligible, prefix, lag, threshold in [
            ("late", u["incoming"] > 32, "early", "incoming", 0.20),
            ("back", y["hit"], "hit", "exit", 0.40),
            ("safe", y["deal"], "deal", "outgoing", 0.20),
        ]:
            scores = {}
            for key in ("p", "base", "no_move", "cover"):
                x = matrix[k][:, models[key]]
                reg = np.eye(x.shape[1]) * 20
                reg[0, 0] = 0
                pred = np.zeros(len(k))
                for tr, te in splits:
                    keep = tr[code] & eligible[k]
                    block = x[keep]
                    beta = np.linalg.solve(block.T @ block + reg, block.T @ y[label][k[keep]])
                    pred[te[code]] = (x[te[code]] @ beta).clip(0, 1)
                total = p[key][prefix][k]
                if prefix == "early":
                    total = 1 - total
                scores[key] = pred * total
                u.setdefault("phase_" + key + "_" + label, np.zeros(len(r)))[k] = scores[key]
            for key, compare in dict(
                direct=p["p"][label][k], base=scores["base"], no_move=scores["no_move"], cover=scores["cover"]
            ).items():
                truth = y[label][k]
                loss = (scores["p"] - truth) ** 2
                ref = (compare - truth) ** 2
                rows.append(
                    dict(
                        test="phase",
                        shift=shift,
                        label=label,
                        model="phase",
                        ref=key,
                        n=len(k),
                        rate=truth.mean(),
                        a=loss.mean(),
                        b=ref.mean(),
                        **boot(ref - loss),
                    )
                )
            for key, pred in dict(phase=scores["p"], initial=scores["base"]).items():
                q = np.flatnonzero(pred >= threshold)
                if len(q) < 10:
                    continue
                idx = q[first(r[k[q]], u["clock"][k[q]], pred[q])]
                m = k[idx]
                success = y[label][m]
                val = u[lag][m][success]
                rows.append(
                    dict(
                        test="alert",
                        shift=shift,
                        label=label,
                        model=key,
                        scope=str(threshold),
                        n=len(m),
                        rate=success.mean(),
                        a=success.sum(),
                        b=pred[idx].mean(),
                        lead=np.median(val) / 64 if len(val) else np.nan,
                        half=(val > 32).sum(),
                        second=(val > 64).sum(),
                        **bootstrap(d, r[m])(success - pred[idx]),
                    )
                )


def pair_watch(d, u, t, dist, bearing, p, rows):
    # Balance measured approach and resource differences among Watch
    # cases, keeping distinct rounds and not using labels to pair.
    from scipy.spatial.distance import cdist

    row, r = u["row"], u["r"]
    state = np.c_[
        dist / 650,
        bearing / 30,
        u["old_speed"] / 175,
        u["old_open"] * 2,
        u["hp"] / 100,
        u["allies"] / 3,
        u["foes"] / 3,
        u["damage"] * 0.8,
        u["shot"],
        t["loud"][row] * 0.5,
        t["close"][row] * 0.5,
        u["ready"] * 0.5,
    ]
    travel = np.c_[state, u["speed"] / 100, u["turn"] / 65, u["advance"] / 60, u["sideways"] / 60]
    for shift in (16, 32):
        mask = (u["shift"] == shift) & u["watch"]
        left = np.flatnonzero(mask & u["break_line"])
        right = np.flatnonzero(mask & ~u["break_line"])
        for key, features in [("context", state), ("movement", travel)]:
            cost = cdist(features[left], features[right])
            valid = (r[left, None] != r[right]) & (np.abs(dist[left, None] - dist[right]) < 500)
            valid &= (u["shot"][left, None] == u["shot"][right]) & (cost < 2.25)
            a, b = np.where(valid)
            used = set()
            pairs = []
            for pos in np.argsort(cost[a, b], kind="stable"):
                j, k = left[a[pos]], right[b[pos]]
                if r[j] in used or r[k] in used:
                    continue
                pairs.append((j, k))
                used.update([r[j], r[k]])
            if len(pairs) < 10:
                continue
            choice = np.asarray(pairs).T.ravel()
            calc = contrast(d, r[choice], u["break_line"][choice])
            for label, val in dict(
                hit=u["hit"],
                same=u["same_hit"],
                other=u["hit"] & ~u["same_hit"],
                back=u["back"],
                deal=u["deal"],
                win=u["win"],
                speed=u["speed"],
                prior_speed=u["old_speed"],
                turn=u["turn"],
                dist=dist,
                angle=bearing,
                damage=u["damage"],
                hit_sight=u["hit"] - p["sight"]["hit"],
            ).items():
                rows.append(dict(test="matched", shift=shift, scope=key, label=label, **calc(val[choice])))


def audit_lines(d, t, x, v, fall, ev, u, p, rows):
    # Resolve next damaging source retrospectively. Contact at Rowan
    # was estimated visible; never export a hidden identity.
    r, row, i = u["r"], u["row"], u["i"]
    target, contact, _ = closest(x[row, 2], v[row, 2, i], i)
    np.testing.assert_array_equal(target >= 0, u["other"])
    alive = (target >= 0) & (fall[r, target] > u["clock"])
    log = ev[
        (ev[:, 5] == 0)
        & (ev[:, 6] > 0)
        & (ev[:, 4] > 0)
        & (ev[:, 2] >= 0)
        & (ev[:, 3] >= 0)
        & (ev[:, 2] // 5 != ev[:, 3] // 5)
    ]
    keys = np.stack([log[:, 0], log[:, 1], log[:, 3], log[:, 2]], axis=1)

    def packed(z):
        a, b, c, h = z.T
        return ((a.astype(np.int64) * 10**7 + b) * 10 + c) * 10 + h

    assert log[:, 1].max() < 10**7
    inv = np.stack([r, u["clock"] + u["incoming"], i, target], axis=1)
    same = alive & u["hit"] & np.isin(packed(inv), packed(keys))
    u["same_hit"] = same
    u["surviving_contact"] = alive
    dist = np.linalg.norm(torso(contact) - eye(x[row, 2, i]), axis=1)
    bearing = angle(gaze(x[row, 2, i]), torso(contact) - eye(x[row, 2, i]))
    pair_watch(d, u, t, dist, bearing, p, rows)
    for shift in (16, 32):
        at = (u["shift"] == shift) & u["has_line"] & alive
        watch = (u["shift"] == shift) & u["watch"]
        assert np.all(~watch | at)
        for key, a, mask in [
            ("watch", u["break_line"], watch),
            ("watch_exact", u["break_line"], watch & (u["dt"] == shift)),
            ("watch_reverse", u["reverse"], watch),
            ("watch_prior", u["projected"], watch),
            ("watch_clean", u["break_line"], watch & ~u["damage"]),
            ("watch_shot", u["break_line"], watch & u["shot"]),
            ("live", u["break_line"], at),
            ("live_exact", u["break_line"], at & (u["dt"] == shift)),
            ("reverse", u["reverse"], at),
            ("projected", u["projected"], at),
            ("uninjured", u["break_line"], at & ~u["damage"]),
            ("unseen", u["break_line"], at & ~u["seen"]),
            ("other_break", u["break_line"], (u["shift"] == shift) & u["has_line"] & ~u["other"]),
        ]:
            k = np.flatnonzero(mask)
            if min(a[k].sum(), (~a[k]).sum()) < 15:
                continue
            contrast0 = contrast(d, r[k], a[k])
            values = dict(
                hit=u["hit"],
                back=u["back"],
                deal=u["deal"],
                seen=u["seen"],
                win=u["win"],
                hit_base=u["hit"] - p["base"]["hit"],
                hit_events=u["hit"] - p["events"]["hit"],
                hit_sight=u["hit"] - p["sight"]["hit"],
                hit_active=u["hit"] - p["active"]["hit"],
            )
            if key.startswith("watch"):
                values.update(
                    forecast=p["p"]["hit"],
                    gate=p["gate"]["hit"],
                    speed=u["speed"],
                    shot=u["shot"],
                    late=u["late"],
                    excess=u["hit"] - p["p"]["hit"],
                )
            if key != "other_break":
                values.update(same=same, different=u["hit"] & ~same, range=dist, angle=bearing)
            for label, val in values.items():
                rows.append(dict(test="line", shift=shift, label=label, scope=key, **contrast0(val[k])))


def run(rows):
    d, z, ev, fall, killer, gun, t, x, v, shots, heard, fire, outgoing, others, dist = base()
    raw = sounds(z, t, ev, x, heard)
    mat, forms, _ = design(d, z, ev, t, x, v, shots, heard, others, dist, raw)
    np.testing.assert_allclose(mat[:, 8], t["age"] / 64)
    mat[:, 8] = 0  # Injury time of fallen rival is not known in general.
    u = landmarks(z, t, fall)
    row, r, i = u["row"], u["r"], u["i"]
    now = z["x"][u["e"], z["off"].searchsorted(u["age"])]
    vis = vision(d, z, t, x, v, u, now)
    action = events(z, ev, t, u)
    matrix, models = design_update(t, x, u, now, *vis, *action, mat[:, forms["full"]])
    assert np.isfinite(matrix).all()
    when = fall[r, i]
    by = killer[r, i]
    lost = when <= t["clock"][row] + 128
    u["exit"] = np.where(lost, when - u["clock"], 999)
    back = lost & (by >= 0) & (by // 5 != i // 5) & gun[r, i] & (fall[r, by] > when)
    hit = u["incoming"] <= 128
    deal = u["outgoing"] <= 128
    assert np.all(~back | hit)
    y = dict(
        hit=hit,
        deal=deal,
        late=hit & (u["incoming"] > 32),
        back=back,
        safe=deal & ~hit & ~lost,
        win=d.win.to_numpy()[r] == (i < 5),
        first_hit=hit & (u["incoming"] < u["outgoing"]),
        early_back=back & (u["exit"] <= 32),
        early=u["incoming"] <= 32,
    )
    u.update(y)
    with np.load(OUT / "rowanview-local.npz") as f:
        np.testing.assert_array_equal(u["back"], f["back"][row])
        np.testing.assert_array_equal(u["damage"], f["incoming"][row] <= u["dt"])
        np.testing.assert_array_equal(u["dealt"], f["outgoing"][row] <= u["dt"])
        np.testing.assert_array_equal(u["shot"], f["fire"][row] <= u["dt"])
    target = np.column_stack(list(y.values()))
    preds = {k: np.zeros_like(target, dtype=float) for k in models}
    for shift in [16, 32]:
        mask = u["shift"] == shift
        res = fit(d, r[mask], matrix[mask], target[mask], models)
        for name, p in res.items():
            preds[name][mask] = p
    p = {key: dict(zip(y, w.T, strict=True)) for key, w in preds.items()}
    for model in ("p", "base", "motion", "events", "sight", "cover", "no_move", "gate"):
        u.update({model + "_" + label: value for label, value in p[model].items()})
    staged(d, u, y, p, matrix, models, rows)
    audit_lines(d, t, x, v, fall, ev, u, p, rows)
    np.savez_compressed(OUT / "lindenview-local.npz", **u)
    return d, t, u, y, p


def evaluate(d, t, u, y, p, rows):
    r, clock = u["r"], u["clock"]
    for shift in (16, 32):
        at = u["shift"] == shift
        active = np.flatnonzero(at)
        once = np.zeros(len(r), bool)
        once[active[first(r[active], clock[active], np.zeros(len(active)))]] = True
        scopes = dict(
            all=at,
            exact=at & (u["dt"] == shift),
            first=once,
            clean=at & ~u["damage"],
            quiet=at & ~u["shot"] & ~u["damage"],
            blind=at & ~u["seen"],
            trade=at & u["trade"],
            line=at & u["has_line"],
            fresh=at & u["close"],
            watch=at & u["watch"],
        )
        for scope, mask in scopes.items():
            k = np.flatnonzero(mask)
            boot = bootstrap(d, r[k])
            pairs = [("p", "base"), ("p", "no_move"), ("p", "cover"), ("motion", "base")]
            if scope in ("all", "watch"):
                pairs.extend([("gate", "p"), ("gate", "roster"), ("gate", "mirror"), ("gate", "lag")])
            if scope == "all":
                pairs.extend(
                    [
                        ("events", "base"),
                        ("active", "events"),
                        ("sight", "active"),
                        ("open", "sight"),
                        ("cover", "open"),
                        ("cover", "projected"),
                        ("cover", "reverse"),
                        ("p", "events"),
                        ("p", "peer"),
                        ("p", "gun"),
                        ("p", "step"),
                    ]
                )
            for name, ref in pairs:
                for label in y if scope == "all" else ("hit", "back"):
                    v = y[label][k]
                    a = (v - p[name][label][k]) ** 2
                    b = (v - p[ref][label][k]) ** 2
                    rows.append(
                        dict(
                            test="score",
                            shift=shift,
                            scope=scope,
                            model=name,
                            ref=ref,
                            label=label,
                            n=len(k),
                            rate=v.mean(),
                            a=a.mean(),
                            b=b.mean(),
                            **boot(b - a),
                        )
                    )
        for key, flag in dict(maintain=u["exposed"], broken=u["watch"] & u["break_line"], monitor=u["watch"]).items():
            m = np.flatnonzero(at & flag)
            k = m[first(r[m], clock[m], p["gate"]["hit"][m])]
            for label in ("hit", "same_hit", "back", "deal"):
                success = u[label][k]
                lag = u[{"back": "exit", "deal": "outgoing"}.get(label, "incoming")][k][success]
                row = dict(
                    test="rule",
                    shift=shift,
                    scope=key,
                    label=label,
                    n=len(k),
                    rate=success.mean(),
                    a=success.sum(),
                    lead=np.median(lag) / 64 if len(lag) else np.nan,
                    half=(lag > 32).sum(),
                    second=(lag > 64).sum(),
                    **bootstrap(d, r[k])(success.astype(float)),
                )
                if label != "same_hit":
                    row.update(b=p["gate"][label][k].mean())
                rows.append(row)
        for label, cuts in dict(hit=[0.35, 0.5, 0.65], back=[0.25, 0.4], late=[0.20, 0.3], deal=[0.35, 0.5]).items():
            for model in ("p", "base", "events"):
                pred = p[model][label]
                for cut in cuts:
                    m = np.flatnonzero(at & (pred >= cut))
                    if len(m) < 15:
                        continue
                    k = m[first(r[m], clock[m], pred[m])]
                    success = y[label][k]
                    lag = u[{"back": "exit", "deal": "outgoing"}.get(label, "incoming")][k][success]
                    rows.append(
                        dict(
                            test="alert",
                            shift=shift,
                            scope=str(cut),
                            model=model,
                            label=label,
                            n=len(k),
                            rate=success.mean(),
                            a=success.sum(),
                            b=pred[k].mean(),
                            lead=np.median(lag) / 64 if len(lag) else np.nan,
                            half=(lag > 32).sum(),
                            second=(lag > 64).sum(),
                            **bootstrap(d, r[k])(success - pred[k]),
                        )
                    )
        for key, action, subset in [
            ("broken", u["break_line"], u["has_line"]),
            ("ongoing", u["break_line"], u["has_line"] & u["other"]),
            ("clean_break", u["break_line"], u["has_line"] & ~u["damage"]),
            ("closing", u["advance"] > 20, at),
            ("retreat", u["advance"] < -20, at),
            ("brake", u["speed"] < 60, u["old_speed"] >= 125),
            ("fire", u["shot"], at),
            ("turn", u["turn"] >= 25, at),
            ("new_sight", u["seen"], ~u["old_seen"]),
            ("lost_sight", ~u["seen"], u["old_seen"]),
            ("escape", u["old_open"] - u["open"] >= 0.125, at),
            ("quiet_escape", u["old_open"] - u["open"] >= 0.125, ~u["damage"] & ~u["shot"]),
        ]:
            k = np.flatnonzero(at & subset)
            if min(action[k].sum(), (~action[k]).sum()) < 15:
                continue
            calc = contrast(d, r[k], action[k])
            for label in ("hit", "back", "safe", "deal", "win"):
                for ref in ("observed", "base", "events"):
                    out = y[label][k].astype(float)
                    if ref != "observed":
                        out -= p[ref][label][k]
                    rows.append(dict(test="association", shift=shift, scope=key, label=label, model=ref, **calc(out)))


def main():
    rows = []
    d, t, u, y, p = run(rows)
    evaluate(d, t, u, y, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "lindenview.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
