"""Osier, cover after a fresh potential step and before contact. Development only.

Preselected primary: harm Brier, cover versus control in fresh. Fit all
83,410 Iroko pauses, report fresh listeners separately. Development only.
Full personal HP, preplant 5v5 with no personal gun discharge since freeze,
no HP decline in the last second, no potential opponent sight sampled at
0, 0.5 or 1s ago using walls, viewport, smoke, scope and flash estimates.
Teammate and public telemetry assumed. All ten slots eligible. Step means
an unmatched in-radius anonymous demo step in a 125ms bin at ages 32..63
ticks. Fresh adds no such pulse at ages 64..127. Continuing also has a pulse
at ages 0..31, recent in calls/rules is any pulse within one second. Missing
messages count as zero. Bin occupancy cannot establish hearing, emitter
identity, communication, intent or causality. No unseen opponent positions.

Harm requires personal opposing gun HP exchange in ticks 64..320 with no
personal gun discharge, opposing damage either way, kill or death before
+64. Risk also accepts firing without a hit. Earlier events, no contact and
early ends without the required event are failures. Incoming or outgoing
use the strict first HP direction. Lost or frag require death or killing
before death with clean lead. Won is eventual side victory without lead
gate. Raw ignores lead for harm. Shot means fire in 320 ticks, early is a
lead failure, surprise is incoming gun damage before +64 and before firing.

Estimate static map access at 64 nav points sampled within 1400 units of
the nearest nav node and >100 units away from player, sharing the draw
between past, current, projected and reversed movement. Ignore smoke, flash,
penetration, accuracy, inventory and transient walls for these hypothetical
probes. An opening is a line from a standing hypothetical eye to personal
torso newly clear vs half a second earlier or newly clear after projecting
another half second, capped at 125 horizontal units. Reject center paths
crossing walls. No assertion someone occupies that point or arrives there.

Personal is Iroko personal including own map exposures and cue counts.
Roster adds friendly facing and movement. Geometry adds own alignment and
directions of opening and closing. Control includes static teammate access
to torso at openings and co-reporting of pulses. Cover adds hypothetical
lines any teammate faces within about 25 degrees horizontally. Old uses
prior headings, Wrong permutes headings, Rotated turns each 90 degrees.
Back uses backward projection for the added cover measures. Pair restricts
to teammate sharing a bin, Peer rotates flags. React interacts listener cue
with motion and alignment, Listener swaps listener, During uses last half,
Lead substitutes earlier velocity and an older reference yaw. Shield
interacts cover with cue, Prior substitutes older cue.

Physical tests eye lines and torso samples displaced ±14 units in plan
perpendicular to the static ray. Wide counts visible chest with eye hidden,
High eye visible with center chest hidden, Body both additions. Turn
assesses yaw changes toward openings, Rev swaps yaw timing. Cue interactions
use Step, Wrongcue substitutes the latest half second.
Reaction refits: Bits adds isolated pulse bins, motion and status to
Personal. Status adds pulse interactions with side, gear, clock, spacing
and loud activity. Player interacts pulses with speed, turning, braking,
acceleration and crouch. Past uses earlier motion, Mate another player's
motion, Lag older pulses, Wrong another player's pulses, Angles uses map
opening indicators. Pace compares overlapping subsets against Personal.
In pace recent means latest half only. Fast exceeds 70 units per 0.5s,
Still below 10. Isolated has a pulse bin unshared with all other teammates.

Refit clipped ridge excluding both teams, map and event. Positive score
gain means improved Brier. Series intervals condition on held predictions.
All tests beyond primary are exploratory. Calls and rules take earliest
qualifying clock per round, highest score then lowest slot. Rule uses
Personal forecasts with explicit subsets. Tucked requires at most eight
clear torso probes in the previous pose, rounding adds an opening. Lead
and first report median seconds to damage and first activity on hits.
Second2 counts hits >=2 seconds. Early counts failures of the lead test
among all calls, Lost and Frag count clean-lead events among all calls.
Gain on calls, rules and pace is observed minus forecast.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit
from forkangle16 import Angles
from history16 import OUT, development
from irokoview16 import build
from northview16 import first_call, norm
from pairpaths16 import graph
from rotateroute16 import bootstrap
from sight16 import clear


def nav(scene, tree, pose, ally):
    p = pose[:, -1]
    base = p[:, :3]
    center = base.copy()
    center[:, 2] += 45 - 14 * p[:, 11]
    prev = pose[:, -2, :3].copy()
    prev[:, 2] += 45 - 14 * pose[:, -2, 11]
    delta = center - prev
    delta[:, 2] = 0
    delta *= np.minimum(1, 125 / norm(delta).clip(1))[:, None]
    _, root = tree.query(base)
    unique, inv = np.unique(root, return_inverse=True)
    choices = []
    for node in unique:
        ids = np.sort(tree.query_ball_point(tree.data[node], 1400))
        choices.append(np.random.default_rng(int(node)).choice(ids, 64, replace=len(ids) < 64))
    eyes = tree.data[np.stack(choices)[inv]] + [0, 0, 64]
    ok = norm(eyes - center[:, None]) > 100

    def view(end):
        return (
            clear(scene, eyes.reshape(-1, 3), np.broadcast_to(end[:, None], eyes.shape).reshape(-1, 3)).reshape(
                ok.shape
            )
            & ok
        )

    old = view(prev)
    here = view(center)

    def project(sign):
        end = center + sign * delta
        moving = norm(delta) > 1
        if moving.any():
            moving[moving] = clear(scene, center[moving], end[moving])
        end[~moving] = center[~moving]
        return view(end)

    front = project(1)
    back = project(-1)
    report = np.zeros((len(p), 4, 64), bool)
    # The sparse ray mask includes every opening used below.
    a, b = np.where((front | back | here) & ~(here & old & front & back))
    for k in range(4):
        eye = ally[a, k, :3].copy()
        eye[:, 2] += 64 - 18 * ally[a, k, 11]
        report[a, k, b] = clear(scene, eye, eyes[a, b] - [0, 0, 19])
    return dict(valid=ok, old=old, here=here, front=front, back=back, report=report, eyes=eyes.astype("f"))


def maps(d, h, t):
    r, j = t["r"], t["j"]
    file = OUT / "osierview-grid-local.npz"
    if file.exists():
        with np.load(file) as f:
            np.testing.assert_array_equal(r, f["r"])
            np.testing.assert_array_equal(j, f["j"])
            return {k: f[k] for k in f.files if k not in ("r", "j")}
    mates = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    out = {}
    done = np.zeros(len(r), bool)
    for name, g in d.groupby("map").indices.items():
        tree, _ = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        ang = Angles(name, tree)
        idx = np.flatnonzero(np.isin(r, g))
        for start in range(0, len(idx), 2048):
            part = idx[start : start + 2048]
            pose = h[r[part], :, j[part]]
            ally = h[r[part, None], -1, mates[part]]
            data = nav(ang.scene, tree, pose, ally)
            for key, x in data.items():
                if key not in out:
                    out[key] = np.empty((len(r), *x.shape[1:]), x.dtype)
                out[key][part] = x
            done[part] = True
        del ang
        print(name, len(idx), flush=True)
    assert done.all()
    np.savez(file, r=r, j=j, **out)
    return out


def shoulders(scene, pose, eyes, ok):
    now = pose[:, -1]
    before = pose[:, -2]
    vel = now[:, :3] - before[:, :3]
    vel[:, 2] = 0
    vel *= np.minimum(1, 125 / norm(vel).clip(1))[:, None]

    def torso(p):
        body = p[:, :3].copy()
        body[:, 2] += 45 - 14 * p[:, 11]
        return body

    base = torso(now)
    projected = base + vel
    moved = norm(vel) > 1
    if moved.any():
        moved[moved] = clear(scene, base[moved], projected[moved])
    projected[~moved] = base[~moved]
    masks = []
    for body, pose in [(torso(before), before), (base, now), (projected, now)]:
        eye = body + [0, 0, 19] - np.c_[np.zeros((len(body), 2)), 4 * pose[:, 11]]
        relative = eyes - body[:, None]
        perpendicular = np.stack([relative[:, :, 1], -relative[:, :, 0], np.zeros_like(relative[:, :, 0])], axis=2)
        perpendicular *= 14 / norm(perpendicular).clip(1)[:, :, None]

        def shoot(q):
            return (
                clear(scene, eyes.reshape(-1, 3), np.broadcast_to(q, eyes.shape).reshape(-1, 3)).reshape(ok.shape) & ok
            )

        # Static segment approximation of head, central chest and outer chest.
        visible = shoot(eye[:, None])
        center = shoot(body[:, None])
        chest = center | shoot(body[:, None] + perpendicular) | shoot(body[:, None] - perpendicular)
        masks.append(np.stack([visible, center, chest], axis=1))
    return np.stack(masks, axis=1)


def shoulder_cache(d, h, t, data):
    file = OUT / "osierview-body-local.npz"
    r, j = t["r"], t["j"]
    if file.exists():
        with np.load(file) as f:
            np.testing.assert_array_equal(f["r"], r)
            np.testing.assert_array_equal(f["j"], j)
            return f["mask"]
    mask = np.zeros((len(r), 3, 3, 64), bool)
    for name, g in d.groupby("map").indices.items():
        tree, _ = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        geo = Angles(name, tree)
        idx = np.flatnonzero(np.isin(r, g))
        for start in range(0, len(idx), 2048):
            part = idx[start : start + 2048]
            mask[part] = shoulders(
                geo.scene, h[r[part], :, j[part]], data["eyes"][part].astype(float), data["valid"][part]
            )
        del geo
        print(name, flush=True)
    assert (mask[:, 1, 1] != data["here"]).mean() < 1e-4
    np.savez(file, mask=mask, r=r, j=j)
    return mask


def features(h, r, j, data, pulse):
    me = h[r, -1, j]
    start = h[r, -2, j]
    allies = (j[:, None] // 5) * 5 + (j[:, None] + np.arange(1, 5)) % 5
    group = h[r[:, None], -1, allies]
    before = h[r[:, None], -2, allies]

    def unit(v):
        return v / norm(v).clip(min=1)[..., None]

    def face(yaw):
        return np.stack([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))], axis=-1)

    def dot(a, b):
        return (a * b).sum(-1)

    eyes = data["eyes"]
    seen = data["here"]
    opened = seen & ~data["old"]
    next_open = data["front"] & ~seen
    back = data["back"] & ~seen
    closed = data["old"] & ~seen
    both = opened | next_open
    relative = eyes[:, :, :2] - me[:, None, :2]
    bearing = unit(relative)
    current = dot(bearing, face(me[:, 3])[:, None])
    previous = dot(bearing, face(start[:, 3])[:, None])
    vel = me[:, :2] - start[:, :2]
    pace = norm(vel)
    delta = np.degrees(np.arccos(dot(face(me[:, 3]), face(start[:, 3])).clip(-1, 1)))
    gap = norm(me[:, None, :3] - group[:, :, :3])
    weight = np.exp(-gap / 600)
    align = dot(face(me[:, 3])[:, None], face(group[:, :, 3]))
    group_speed = norm(group[:, :, :2] - before[:, :, :2])

    def volume(mask):
        return np.c_[
            mask.sum(1) / 10,
            mask.any(1),
            (mask & (current < 0)).sum(1) / 10,
            (mask & (current > 0.90)).sum(1) / 10,
            (mask & (previous > 0.90)).sum(1) / 10,
            (current * mask).max(1),
            (norm(relative) * mask).sum(1) / 10000,
        ]

    state = np.c_[
        pace / 100,
        pace < 10,
        pace > 70,
        delta / 90,
        (weight * align).sum(1),
        align.max(1),
        (group_speed * weight).sum(1) / 100,
        (align * weight).max(1),
        weight.max(1),
        weight.sum(1),
    ]
    geom = np.c_[volume(opened), volume(next_open), volume(closed)]
    report = data["report"]
    points = unit(eyes[:, None, :, :2] - group[:, :, None, :2])

    def aim(head):
        return dot(points, face(head)[:, :, None])

    angle = aim(group[:, :, 3])
    actual = (angle > 0.9063) & report
    rotated = (aim(group[:, :, 3] + 90) > 0.9063) & report
    wrong = (aim(np.roll(group[:, :, 3], 1, axis=1)) > 0.9063) & report
    old = (aim(before[:, :, 3]) > 0.9063) & report

    def cover(valid, proposal=next_open):
        active = valid.any(1)

        def stats(mask):
            return np.c_[
                (active & mask).sum(1) / 10,
                (active & mask).any(1),
                (~active & mask).any(1),
                (active & mask & (current < 0.90)).any(1),
                ((current > 0.90) & active & mask).any(1),
            ]

        return np.c_[stats(opened), stats(proposal)]

    def turn(heading, velocity):
        return np.c_[
            ((current - heading) * both).max(1),
            ((current - heading) * both).min(1),
            (dot(bearing, velocity[:, None]) * both).max(1) / 100,
            (dot(bearing, velocity[:, None]) * both).min(1) / 100,
        ]

    motion = turn(previous, vel)
    early = turn(dot(bearing, face(h[r, -3, j, 3])[:, None]), h[r, -3, j, :2] - h[r, -4, j, :2])
    solo = pulse[:, 0, 1].any(1)
    fresh = solo & ~pulse[:, 0, 2:].any((1, 2))
    shared = (pulse[:, 1:, 1] & pulse[:, 0, None, 1]).any(2)

    def together(link):
        return cover(actual & link[:, :, None])

    unguarded = (both & ~actual.any(1)).any(1)
    ready = (both & actual.any(1)).any(1)
    z = dict(
        state=state,
        geom=geom,
        access=cover(report),
        actual=cover(actual),
        wrong=cover(wrong),
        rotated=cover(rotated),
        old=cover(old),
        back=cover(actual, back),
        pair=together(shared),
        peer=together(np.roll(shared, 1, axis=1)),
        step=np.c_[shared.sum(1), (weight * shared).sum(1), fresh],
        motion=motion,
        early=early,
        react=motion * solo[:, None],
        lead=early * solo[:, None],
        listener=motion * pulse[:, 1, 1].any(1)[:, None],
        during=motion * pulse[:, 0, 0].any(1)[:, None],
        shield=cover(actual) * solo[:, None],
        prior=cover(actual) * pulse[:, 0, 3].any(1)[:, None],
    )
    flags = dict(
        fresh=fresh,
        step=solo,
        opening=both.any(1),
        opened=opened.any(1),
        expected=next_open.any(1),
        uncovered=unguarded,
        covered=ready,
        in_cover=~data["old"].any(1),
        double=shared.any(1),
        pace=pace,
        turn=delta,
        front=(both & (current > 0.9)).any(1),
        opening_n=both.sum(1),
        away=(both & (current < 0)).any(1),
    )
    return z, flags


def design(h, t, x, forms, data):
    r, j = t["r"], t["j"]
    mates = j[:, None] // 5 * 5 + (j[:, None] + np.arange(5)) % 5
    with np.load(OUT / "marshview-rhythm-local.npz") as f:
        k = np.full((len(h), 10), -1)
        k[f["r"], f["j"]] = np.arange(len(f["r"]))
        assert np.all(k[r[:, None], mates] >= 0)
        pulse = f["bits"][k[r[:, None], mates]]
    out = {}
    flags = {}
    for start in range(0, len(r), 2048):
        ix = slice(start, min(start + 2048, len(r)))
        z, b = features(h, r[ix], j[ix], {name: v[ix] for name, v in data.items()}, pulse[ix])
        for name, v in z.items():
            out.setdefault(name, []).append(v)
        for name, v in b.items():
            flags.setdefault(name, []).append(v)
    t.update({name: np.concatenate(v) for name, v in flags.items()})
    np.testing.assert_array_equal(t["fresh"], (t["old_bins"] > 0) & t["silent"])
    cols = {}
    matrix = [x[:, forms["personal"]]]
    start = matrix[0].shape[1]
    base = np.arange(start)
    for key, v in out.items():
        a = np.vstack(v)
        matrix.append(a / 2)
        cols[key] = np.arange(start, start + a.shape[1])
        start += a.shape[1]
    raw = np.r_[base, cols["state"]]
    geo = np.r_[raw, cols["geom"], cols["motion"]]
    control = np.r_[geo, cols["access"], cols["step"]]
    active = np.r_[control, cols["actual"]]
    sets = dict(personal=base, roster=raw, geometry=geo, control=control, cover=active)
    for key in ["wrong", "rotated", "old", "back"]:
        sets[key] = np.r_[control, cols[key]]
    for key in ["pair", "peer", "react", "lead", "listener", "during", "shield", "prior"]:
        sets[key] = np.r_[active, cols[key]]
    mat = np.column_stack(matrix).astype(float)
    assert np.isfinite(mat).all()
    return mat, sets


def run():
    d, h = development()[:2]
    t, u, x, f, y = build(d, h)
    data = maps(d, h, t)
    matrix, sets = design(h, t, x, f, data)
    t["tucked"] = data["old"].sum(1) <= 8
    masks = shoulder_cache(d, h, t, data)
    matrix, sets = posture(h, t, data, masks, matrix, sets)
    del x, data, masks
    y.update(
        early=u["allfirst"] < 64,
        raw=np.minimum(u["lag"], u["outgoing"]) <= 320,
        shot=u["fire"] <= 320,
        surprise=(u["lag"] < 64) & (u["lag"] < u["fire"]),
    )
    rows = []
    r = t["r"]
    print("fresh", t["fresh"].sum(), matrix.shape, flush=True)
    targets = np.column_stack(list(y.values()))
    pred = fit(d, r, matrix, targets, sets)
    evaluate(d, t, u, y, pred, rows)
    compare(d, t, u, y, pred, rows)
    m, paths = rhythm(h, t, matrix, sets)
    pred = fit(d, r, m, targets, paths)
    behavioral(d, t, u, y, pred, rows)
    rule(d, t, u, y, pred, rows)
    pd.DataFrame(rows).to_csv(OUT / "osierview.csv", index=False, float_format="%.8f")


def posture(h, t, data, masks, matrix, sets):
    r, j = t["r"], t["j"]
    seen, body, wide = masks.transpose(2, 0, 1, 3)
    flank = wide & ~seen
    high = seen & ~body

    def views(x):
        return np.c_[x.sum(1) / 10, x.any(1)]

    def history(x):
        return np.c_[views(x[:, 0]), views(x[:, 1]), views(x[:, 2])]

    def openings(x):
        return np.c_[views(x[:, 1] & ~x[:, 0]), views(x[:, 2] & ~x[:, 1])]

    def facing(here, point):
        z = point[:, :, :2] - here[:, None, :2]
        yaw = np.deg2rad(here[:, 3])
        cos = (z[:, :, 0] * np.cos(yaw[:, None]) + z[:, :, 1] * np.sin(yaw[:, None])) / norm(z).clip(1)
        return cos

    yaw = facing(h[r, -1, j], data["eyes"])
    was = facing(h[r, -2, j], data["eyes"])
    front = yaw > 0.8
    opened = (seen[:, 1] & ~seen[:, 0]) | (seen[:, 2] & ~seen[:, 1])
    exposed = flank[:, 1] | flank[:, 2]
    bins = np.c_[history(seen), openings(seen), views(opened & front)]
    near = np.c_[history(flank), openings(flank), views(exposed & front)]
    top = np.c_[history(high), openings(high), views((high[:, 1] | high[:, 2]) & front)]

    def rotate(now, then):
        return np.c_[
            views(opened & (now > 0.8) & (then <= 0.8)),
            views(opened & (now <= 0.8) & (then > 0.8)),
            views(exposed & (now > 0.8) & (then <= 0.8)),
            views(exposed & (now <= 0.8) & (then > 0.8)),
        ]

    t["edge"] = flank[:, 1].any(1)
    t["eye_open"] = opened.any(1)
    t["eye_covered"] = ~seen[:, 0].any(1)
    t["shoulder_open"] = (flank[:, 1] & ~flank[:, 0]).any(1)
    t["no_turn"] = t["turn"] < 10
    t["opening_turn"] = (opened & (yaw > 0.8) & (was <= 0.8)).any(1)
    report = t["step"][:, None]
    blocks = dict(
        eyes=bins,
        chest=near,
        head=top,
        turn=rotate(yaw, was),
        rev=rotate(was, yaw),
        cue=near * report,
        wrongcue=near * (t["bins"] > 0)[:, None],
        cue_eye=bins * report,
        cue_head=top * report,
    )
    idx = {}
    n = matrix.shape[1]
    for name, b in blocks.items():
        idx[name] = np.arange(n, n + b.shape[1])
        n += b.shape[1]
    full = np.r_[sets["cover"], idx["eyes"]]
    whole = np.r_[full, idx["chest"], idx["head"]]
    sets.update(eyes=full, wide=np.r_[full, idx["chest"]], high=np.r_[full, idx["head"]], body=whole)
    for name in ["turn", "rev", "cue", "wrongcue", "cue_eye", "cue_head"]:
        sets[name] = np.r_[whole, idx[name]]
    return np.c_[matrix, np.column_stack(list(blocks.values())) / 2], sets


def compare(d, t, u, y, p, rows):
    r = t["r"]
    fresh = t["fresh"]
    for scope, mask in dict(
        all=r >= 0, step=t["step"], fresh=fresh, covered=fresh & t["eye_covered"], moving=t["pace"] > 70
    ).items():
        if mask.sum() < 15:
            continue
        ci = bootstrap(d, r[mask])
        for k, (task, a) in enumerate(y.items()):
            if task not in ["incoming", "early", "won", "harm", "lost", "raw", "shot", "surprise", "outgoing"]:
                continue
            obs = a[mask]
            score = {name: (obs - v[mask, k]) ** 2 for name, v in p.items()}
            for name, ref in [
                ("eyes", "cover"),
                ("wide", "eyes"),
                ("high", "eyes"),
                ("body", "eyes"),
                ("body", "personal"),
                ("turn", "body"),
                ("turn", "rev"),
                ("cue", "body"),
                ("cue", "wrongcue"),
                ("cue_eye", "body"),
                ("cue_head", "body"),
            ]:
                if task != "harm" and (
                    scope not in ["all", "fresh"] or name not in ["wide", "eyes", "body", "turn", "cue"]
                ):
                    continue
                error, base = score[name], score[ref]
                rows.append(
                    dict(
                        test="physical",
                        scope=scope,
                        task=task,
                        name=name,
                        ref=ref,
                        n=len(obs),
                        events=obs.sum(),
                        rate=obs.mean(),
                        estimate=p[name][mask, k].mean(),
                        brier=error.mean(),
                        base=base.mean(),
                        **ci(base - error),
                    )
                )


def evaluate(d, t, u, y, p, rows):
    r = t["r"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    fresh = t["fresh"]
    seen = t["opening"]
    groups = dict(
        fresh=fresh, all=r >= 0, opened=seen & fresh, step=t["step"], no_step=~t["step"], cover=fresh & t["in_cover"]
    )
    for scope, mask in groups.items():
        if mask.sum() < 10:
            continue
        ci = bootstrap(d, r[mask])
        for col, (task, a) in enumerate(y.items()):
            if task in ["early", "raw", "shot", "surprise"]:
                continue
            if scope not in ("all", "fresh") and task != "harm":
                continue
            truth = a[mask]
            scores = {name: (v[mask, col] - truth) ** 2 for name, v in p.items()}
            for name, ref in [
                ("cover", "control"),
                ("cover", "old"),
                ("cover", "wrong"),
                ("cover", "rotated"),
                ("cover", "back"),
                ("control", "personal"),
                ("geometry", "roster"),
                ("control", "geometry"),
                ("pair", "cover"),
                ("pair", "peer"),
                ("react", "cover"),
                ("react", "lead"),
                ("react", "listener"),
                ("react", "during"),
                ("shield", "cover"),
                ("shield", "prior"),
            ]:
                if task not in ("harm", "incoming", "lost") and ref not in ("control", "personal", "cover"):
                    continue
                a0, b = scores[name], scores[ref]
                rows.append(
                    dict(
                        test="score",
                        scope=scope,
                        task=task,
                        name=name,
                        ref=ref,
                        n=len(truth),
                        events=truth.sum(),
                        rate=truth.mean(),
                        estimate=p[name][mask, col].mean(),
                        brier=a0.mean(),
                        base=b.mean(),
                        **ci(b - a0),
                    )
                )
    for name in ["personal", "control", "cover", "react"]:
        for scope, mask in [("all", r >= 0), ("fresh", fresh), ("step", t["step"])]:
            for threshold in [0.10, 0.15, 0.20, 0.25]:
                risk = p[name][:, 0]
                ix = first_call(t, seq, mask & (risk >= threshold), risk)
                if len(ix) < 10:
                    continue
                yes = y["harm"][ix]
                hits = ix[yes]
                lead = np.minimum(u["lag"], u["outgoing"])[hits]
                rows.append(
                    dict(
                        test="call",
                        scope=scope,
                        task="harm",
                        name=name,
                        n=len(ix),
                        events=yes.sum(),
                        rate=yes.mean(),
                        estimate=risk[ix].mean(),
                        cut=threshold,
                        rounds=len(np.unique(seq[mask])),
                        available=len(np.unique(seq[mask & y["harm"]])),
                        lost=y["lost"][ix].sum(),
                        frag=y["frag"][ix].sum(),
                        won=y["won"][ix].mean(),
                        incoming=y["incoming"][ix].sum(),
                        lead=np.median(lead) / 64 if len(lead) else np.nan,
                        second2=(lead >= 128).sum(),
                        first=np.median(u["allfirst"][hits]) / 64 if len(lead) else np.nan,
                        false=(~yes).sum(),
                        early=(u["allfirst"][ix] < 64).sum(),
                        **bootstrap(d, r[ix])(yes - risk[ix]),
                    )
                )


def rhythm(h, t, matrix, sets):
    # Cue timing x whether the listener is moving as an isolated lead.
    r, j = t["r"], t["j"]
    allies = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    with np.load(OUT / "marshview-rhythm-local.npz") as f:
        index = np.full((len(h), 10), -1)
        index[f["r"], f["j"]] = np.arange(len(f["r"]))
        a = f["bits"][index[r[:, None], allies]]
        b = f["bits"][index[r, j]]

    def rhythm(c, buddies):
        isolated = (c & ~buddies.any(1)).sum(2)
        count = c.sum(2)
        newest, old = count[:, 0], count[:, 1]
        return np.c_[
            isolated[:, :2],
            newest > 0,
            old > 0,
            newest + old >= 2,
            newest + old >= 4,
            (newest >= 1) & (old >= 1),
            isolated[:, :2].sum(1) >= 2,
        ]

    prior = rhythm(b[:, 2:], a[:, :, 2:])
    peer = rhythm(a[:, 0], np.concatenate([b[:, None], a[:, 1:]], axis=1))
    act = rhythm(b, a)

    def stance(k, slot):
        speed = norm(h[r, k, slot, :2] - h[r, k - 1, slot, :2])
        pace = norm(h[r, k - 1, slot, :2] - h[r, k - 2, slot, :2])
        yaw = h[r, k, slot, 3]
        diff = np.deg2rad(yaw - h[r, k - 1, slot, 3])
        diff = abs(np.rad2deg(np.arccos(np.cos(diff).clip(-1, 1))))
        return np.c_[
            speed < 10,
            speed > 70,
            diff > 20,
            (speed < 20) & (pace > 70),
            (speed > 70) & (pace < 20),
            h[r, k, slot, 11] > 0.5,
        ]

    def interaction(c, m):
        return (c[:, :, None] * m[:, None]).reshape(len(c), -1)

    pace = stance(-1, j)
    before = stance(-3, j)
    other = stance(-1, allies[:, 0])
    role = np.c_[j < 5, t["armed"], t["loud"], t["seconds"] < 20, t["seconds"] > 40, t["gap"] > 600, t["near_shot"]]
    lane = np.c_[t["opened"], t["expected"], t["covered"], t["shoulder_open"], t["opening_turn"], t["eye_open"]]
    blocks = dict(
        info=np.c_[act, pace, role],
        status=interaction(act, role),
        player=interaction(act, pace),
        lag=interaction(prior, pace),
        wrong=interaction(peer, pace),
        past=interaction(act, before),
        mate=interaction(act, other),
        angles=interaction(act, lane),
    )
    t["isolated"] = act[:, 0] + act[:, 1] > 0
    t["run"] = pace[:, 1]
    t["still"] = pace[:, 0]
    t["continuing"] = (t["old_bins"] > 0) & (t["bins"] > 0)
    t["stopped"] = pace[:, 3]
    start = matrix.shape[1]
    ids = {}
    for name, v in blocks.items():
        ids[name] = np.arange(start, start + v.shape[1])
        start += v.shape[1]
    use = sets["personal"]
    base = np.r_[use, ids["info"]]
    role_set = np.r_[base, ids["status"]]
    paths = dict(personal=use, bits=base, status=role_set)
    for key in ["player", "lag", "wrong", "past", "mate", "angles"]:
        paths[key] = np.r_[role_set, ids[key]]
    cuts = np.unique(np.concatenate(list(paths.values())))
    return np.c_[matrix, np.column_stack(list(blocks.values())) / 2][:, cuts], {
        k: np.searchsorted(cuts, v) for k, v in paths.items()
    }


def behavioral(d, t, u, y, p, rows):
    r = t["r"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    for scope, mask in dict(all=r >= 0, fresh=t["fresh"], step=t["step"], any=t["step"] | (t["bins"] > 0)).items():
        ci = bootstrap(d, r[mask])
        for k, (name, b) in enumerate(y.items()):
            if name not in ["harm", "early", "won", "incoming", "lost"]:
                continue
            truth = b[mask]
            err = {key: (v[mask, k] - truth) ** 2 for key, v in p.items()}
            for key, ref in [
                ("bits", "personal"),
                ("status", "bits"),
                ("player", "status"),
                ("player", "personal"),
                ("player", "wrong"),
                ("player", "past"),
                ("player", "mate"),
                ("player", "lag"),
                ("angles", "status"),
            ]:
                if name != "harm" and (ref != "personal" or scope not in ["all", "fresh"]):
                    continue
                rows.append(
                    dict(
                        test="reaction",
                        scope=scope,
                        task=name,
                        name=key,
                        ref=ref,
                        n=mask.sum(),
                        events=truth.sum(),
                        rate=truth.mean(),
                        estimate=p[key][mask, k].mean(),
                        brier=err[key].mean(),
                        base=err[ref].mean(),
                        **ci(err[ref] - err[key]),
                    )
                )
    for scope, flag in dict(
        fresh=t["fresh"], step=t["step"], continuing=t["continuing"], recent=(t["bins"] > 0) & ~t["step"]
    ).items():
        for zone, test in dict(
            all=r >= 0,
            fast=t["run"],
            still=t["still"],
            brake=t["stopped"],
            open=t["opening"],
            no_open=~t["opening"],
            covered=t["covered"],
            alone=t["opening"] & ~t["covered"],
            isolated=t["isolated"],
            shared=~t["isolated"],
            eye_open=t["eye_open"],
            edge=t["shoulder_open"],
            facing=t["opening_turn"],
            turn=t["turn"] > 20,
        ).items():
            take = flag & test
            if take.sum() < 20:
                continue
            actual = y["harm"][take]
            base = p["personal"][take, 0]
            rows.append(
                dict(
                    test="pace",
                    scope=scope,
                    task="harm",
                    name=zone,
                    n=len(base),
                    events=actual.sum(),
                    rate=actual.mean(),
                    estimate=base.mean(),
                    early=y["early"][take].sum(),
                    incoming=y["incoming"][take].sum(),
                    lost=y["lost"][take].sum(),
                    frag=y["frag"][take].sum(),
                    won=y["won"][take].mean(),
                    **bootstrap(d, r[take])(actual - base),
                )
            )
    for scope, mask in dict(all=r >= 0, fresh=t["fresh"], recent=t["step"] | (t["bins"] > 0)).items():
        for key in ["status", "player"]:
            score = p[key][:, 0]
            for cut in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
                ix = first_call(t, seq, mask & (score >= cut), score)
                if len(ix) < 10:
                    continue
                outcome = y["harm"][ix]
                hits = ix[outcome]
                lead = np.minimum(u["lag"], u["outgoing"])[hits]
                rows.append(
                    dict(
                        test="call",
                        scope=scope,
                        task="harm",
                        name=key,
                        n=len(ix),
                        events=outcome.sum(),
                        rate=outcome.mean(),
                        estimate=score[ix].mean(),
                        cut=cut,
                        rounds=len(np.unique(seq[mask])),
                        available=len(np.unique(seq[mask & y["harm"]])),
                        lost=y["lost"][ix].sum(),
                        frag=y["frag"][ix].sum(),
                        won=y["won"][ix].mean(),
                        incoming=y["incoming"][ix].sum(),
                        lead=np.median(lead) / 64 if len(lead) else np.nan,
                        second2=(lead >= 128).sum(),
                        first=np.median(u["allfirst"][hits]) / 64 if len(lead) else np.nan,
                        false=(~outcome).sum(),
                        early=(u["allfirst"][ix] < 64).sum(),
                        **bootstrap(d, r[ix])(outcome - score[ix]),
                    )
                )
                if cut == 0.25 and scope == "recent" and key == "player":
                    for ok in [outcome & (u["allfirst"][ix] >= 128), ~outcome & (u["allfirst"][ix] > 320)]:
                        if ok.any():
                            i = ix[ok][0]
                            print(
                                "call",
                                r[i],
                                t["j"][i],
                                t["fresh"][i],
                                t["old_bins"][i],
                                t["bins"][i],
                                t["pace"][i],
                                t["turn"][i],
                                t["opening"][i],
                                score[i],
                                u["allfirst"][i],
                                u["lag"][i],
                                u["outgoing"][i],
                            )


def rule(d, t, u, y, p, rows):
    r = t["r"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    score = p["personal"][:, 0]
    fresh = t["fresh"]
    late = np.minimum(u["lag"], u["outgoing"])
    for scope, mask in dict(fresh=fresh, step=t["step"], recent=t["step"] | (t["bins"] > 0)).items():
        for name, path in dict(
            first=r >= 0,
            opening=t["opening"],
            covered=t["covered"],
            shift=t["opening_turn"],
            alone=t["opening"] & ~t["covered"],
            tucked=t["tucked"],
            rounding=t["tucked"] & t["opening"],
            repeat=t["continuing"],
            edge=t["shoulder_open"],
        ).items():
            for cut in [0, 0.15, 0.25]:
                ix = first_call(t, seq, mask & path & (score >= cut), score)
                if len(ix) < 20:
                    continue
                event = y["harm"][ix]
                hits = ix[event]
                rows.append(
                    dict(
                        test="rule",
                        scope=scope,
                        name=name,
                        task="harm",
                        cut=cut,
                        n=len(ix),
                        events=len(hits),
                        false=(~event).sum(),
                        rate=event.mean(),
                        estimate=score[ix].mean(),
                        rounds=len(np.unique(seq[mask])),
                        incoming=y["incoming"][ix].sum(),
                        lost=y["lost"][ix].sum(),
                        frag=y["frag"][ix].sum(),
                        won=y["won"][ix].mean(),
                        early=y["early"][ix].sum(),
                        second2=(late[hits] >= 128).sum(),
                        first=np.median(u["allfirst"][hits]) / 64 if len(hits) else np.nan,
                        lead=np.median(late[hits]) / 64 if len(hits) else np.nan,
                        **bootstrap(d, r[ix])(event - score[ix]),
                    )
                )


if __name__ == "__main__":
    run()
