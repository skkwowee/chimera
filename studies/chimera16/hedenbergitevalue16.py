"""Hedenbergite. When does the shooter turn toward a teammate of the wounded player?

Development injuries from Augite. At impact the shooter must point within
10 degrees of the victim and at least 5 degrees farther from the prospective
helper. Check poses every 8 ticks to 64, then every 16 ticks to 128.
The shooter turns at least 8 degrees from impact toward a live teammate
of the victim, comes within 8 degrees of that teammate, improves by 6
degrees over frozen facing at the same future positions, and is at least
5 degrees closer to the helper than to the surviving victim. Require an
estimated head, body or shoulder ray through static map, smoke and flash
proxies. While the victim lives, this is not evidence of intent or rescue.

Pre requires the first measured turn strictly before any allied gun damage
to the shooter. Alive and Post split Pre before and after victim death.
Held requires a victim ray at that first turn, Both also a prior selected
helper gunshot since injury. Continuous requires every sampled victim ray
through the first turn. No_return excludes any allied hit by 2 seconds.
Step and shot are emissions since injury before the turn. Recent and
nearstep concern emissions 16 to 32 ticks before the turn, possibly prior
to injury, with nominal range 1100 for steps. Prior_view freezes the last
sample 16 ticks earlier. Counts are descriptive and can overlap.

Named tasks condition retrospectively on a unique pre-hit turn and at
least two eligible live helpers at query. Named0 queries at injury, others
16, 32 or 64 ticks before the turn. Fit ridge on within-group differences.
Identity accuracy is a diagnostic with known event occurrence and timing.
Prospective tasks instead start at impact or 16 or 32 ticks later, with
the original pair alive and no earlier turn or allied hit. Keep all clocks
meeting those criteria even without a candidate. Lag shifts emissions by
16 ticks. Wrong rotates their source among eligible helpers. Swap rotates
sight. No feature uses observations after the query.

Gate integrates pre-hit turn probabilities over time bins and assigns
victim status with a logistic model trained on turns. Win prices condition
on victim death, Alive and Post, integrated using held forecasts and a
training-only death fraction among Alive. Alert rows use the first
crossing per eligible round and lead to turn on positives. Series intervals
condition on fitted predictions. Repeated wounds and selection limit inference.
"""

import time
from pathlib import Path

import arfvedsonitevalue16 as ar
import augitevalue16 as u
import crocidolitevalue16 as c
import diopsidevalue16 as d
import numpy as np
import pandas as pd
from focalcover16 import cast
from refugegrid16 import read
from scipy.special import expit
from sight16 import TriangleMesh, rtcore_scene
from startcover16 import clouds, obscured

FILE = c.OUT / "hedenbergitevalue.csv"
DT = np.array([-16, -8, 0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128])
NOW = 2


def eye(p):
    x = p[..., :3].copy()
    x[..., 2] += 64 - 18 * p[..., 11]
    return x


def face(p):
    y, b = np.moveaxis(np.deg2rad(p[..., 3:5]), -1, 0)
    return np.stack([np.cos(y) * np.cos(b), np.sin(y) * np.cos(b), -np.sin(b)], -1)


def angle(a, b):
    return np.rad2deg(np.arccos((a * b).sum(-1).clip(-1, 1)))


def visibility(z, frame, roles):
    r, v, j, _, _, _ = roles
    f = read()

    def key(data):
        return (data["r"] * 10**7 + data["tick"]) * 10 + data["j"]

    _, ix, idx = np.intersect1d(key(z), key(f), return_indices=True)
    np.testing.assert_array_equal(ix, r)
    np.testing.assert_array_equal(f["i"][idx], j)
    np.testing.assert_array_equal(f["off"][np.searchsorted(f["off"], DT)], DT)
    pos = f["x"][idx[:, None], np.searchsorted(f["off"], DT)]
    np.testing.assert_array_equal(pos[:, NOW], z["x"][:, 0])
    slot = np.arange(10)
    rival = slot // 5 == v[:, None] // 5
    live = pos[:, :, :, 5] > 0
    source = pos[r, :, j]
    origin = eye(source)
    head = eye(pos)
    body = pos[..., :3].copy()
    body[..., 2] += 45 - 14 * pos[..., 11]
    facing = face(source)
    src = facing[:, NOW, None]
    rotate = angle(src, facing)

    def view(axis):
        return np.minimum(*(angle(axis[:, :, None], c.unit(w - origin[:, :, None])) for w in [head, body]))

    actual = view(facing)
    fixed = view(src)
    valid = live & rival[:, None] & (source[:, :, 5, None] > 0)
    duration = source[:, :, 14]
    flashed = np.zeros(duration.shape, bool)
    for a, b in enumerate(DT):
        for prev in np.where((b > DT) & (b - 64 <= DT))[0]:
            flashed[:, a] |= (duration[:, a] != duration[:, prev]) & (duration[:, a] > (b - DT[prev]) / 64)
    tm = frame.iloc[np.repeat(r, len(DT))].reset_index(drop=True)
    tm["seconds"] = (z["sec"][:, None] + DT / 64).ravel()
    cloud = clouds(tm)
    vis = np.zeros(valid.shape, dtype="f")
    for name, rows in frame.groupby("map").indices.items():
        triangles = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, triangles)
        row, k, h = np.nonzero(valid[rows])
        i = rows[row]
        visible = cast(scene, source[i, k], pos[i, k, h]).mean(1)
        smoke = obscured(cloud, i * len(DT) + k, origin[i, k], body[i, k, h])
        vis[i, k, h] = visible * ~smoke * ~flashed[i, k]
        del mesh, scene, triangles
    return dict(pos=pos, live=live, source=source, facing=facing, rotate=rotate, vis=vis, actual=actual, fixed=fixed)


def signals(z, roles, args, o):
    r, v, j, _, _, _ = roles
    with np.load(c.OUT / "popfire-local.npz") as file:
        at, e = c.window(file["events"], z["r"], z["tick"] - 96, 224)
    _, t, actor, target, gun, kind, hp = e.T
    t = t - z["tick"][at]
    fire = (actor >= 0) & (gun == 1) & (kind == 2)
    step = (actor >= 0) & (kind == 3)
    wound = (kind == 0) & (hp > 0) & (actor == j[at]) & (target >= 0) & (gun == 1) & (target // 5 == v[at] // 5)

    def first(flag, who, start=0):
        use = flag & (t > start)
        times = np.full((len(r), 10), 999)
        np.minimum.at(times, (at[use], who[use]), t[use])
        return times

    cue = {}
    for start in (-16, 0, 8, 16, 32):

        def latest(flag, cut=start):
            use = flag & (t <= cut)
            values = np.full((len(r), 10), -999)
            np.maximum.at(values, (at[use], actor[use]), t[use])
            return values

        cue[start] = dict(shot=latest(fire), step=latest(step))
    for key, flag in [("allshot", fire), ("allstep", step)]:
        cue[key] = np.stack([latest(flag, k) for k in DT], 1)
    cue["harm"] = first(wound, target)
    cue["shot"] = first(fire, actor)
    cue["step"] = first(step, actor)
    cue["prior"] = first(fire, actor, -32)
    np.testing.assert_array_equal(
        np.minimum(o["fire"], 129), np.minimum(cue["shot"], 129) * args["friends"] + (~args["friends"]) * 129
    )
    return cue


def targets(z, roles, vis, args, o, signal):
    r, v, j, _, _, _ = roles
    allies = args["friends"]
    a = vis["actual"]
    b = vis["fixed"]
    current = a[:, NOW]
    visible = vis["vis"]
    err_v = a[r, :, v]
    live_v = vis["live"][r, :, v]
    focus = (current[r, v, None] <= 10) & (current >= current[r, v, None] + 5) & allies
    off = (a + 5 <= err_v[:, :, None]) | ~live_v[:, :, None]
    turn = (vis["rotate"] >= 8) & (DT > 0)
    aim = (a <= 8) & (a + 6 <= b) & off & turn[:, :, None] & focus[:, None]
    test = aim & (visible > 0)

    def earliest(use):
        return np.where(use, DT[None, :, None], 999).min(1)

    hit = earliest(test)
    first = hit.min(1)
    who = hit.argmin(1)
    reply = o["helper"]
    died = o["victim"]
    yes = first <= 128
    pre = yes & (first < reply)
    early = pre & (first < died)
    post = pre & (first > died)
    repeat = np.zeros_like(test)
    repeat[:, 1:] = test[:, :-1] & test[:, 1:]
    strict = test & (a <= 5) & (b >= a + 10) & (vis["rotate"][:, :, None] >= 12)
    backed = test & (visible[r, :, v, None] > 0)

    def clean(use):
        t = earliest(use).min(1)
        return (t <= 128) & (t < reply) & (t < died)

    at = signal["harm"][r, who]
    hit_first = at < np.minimum(reply, died)
    label = dict(
        turn=yes,
        pre=pre,
        alive=early,
        post=post,
        taken=yes & (reply < first),
        strict=clean(strict),
        both=clean(backed),
        sustain=clean(repeat),
        wounded=early & hit_first & (at >= first),
        cost=early & (at >= first) & (at <= 128),
        before=early & (first < o["repeat"]),
        late=early & (first >= 32),
        safe=early & (died > 128),
        trade=(o["fall"] <= 128) & (o["finish"] > o["fall"]) & (o["finish"] <= o["fall"] + 96),
        reply=reply <= 128,
        death=died <= 128,
        win=z["win"] == (v < 5),
    )
    print("targets", {k: int(w.sum()) for k, w in label.items()})
    for key in ("turn", "pre", "alive", "both", "safe", "post", "taken"):
        m = label[key]
        print(
            "activity",
            key,
            m.sum(),
            np.quantile(first[m], [0.25, 0.5, 0.75]),
            np.sum(signal["shot"][r, who][m] < first[m]),
            np.sum(signal["step"][r, who][m] < first[m]),
            np.mean(label["win"][m]),
        )
    return label, dict(first=first, who=who, focus=focus, times=hit, initial=current, visible=visible)


def gather():
    frame_all, z, frame, roles, panel, info, series, items, parts, masks, args, truth, o, f = u.sample()
    vis = visibility(z, frame, roles)
    cue = signals(z, roles, args, o)
    y, data = targets(z, roles, vis, args, o, cue)
    return frame_all, z, frame, roles, vis, cue, y, data, info, series, args, o, f, masks


def panel(vis, roles, args, cue, data, row, k):
    a = row
    i = np.arange(len(a))
    _, v, j, _, _, _ = roles
    v, j = v[a], j[a]
    prior = np.searchsorted(DT, DT[k] - 16)
    assert np.array_equal(DT[prior], DT[k] - 16)
    mask = data["focus"][a] & vis["live"][a, k]
    peer = c.rotate(mask)
    src = vis["source"][a, k]
    pos = vis["pos"][a, k]
    before = vis["pos"][a, prior]
    distance = c.norm(pos[:, :, :3] - src[:, None, :3])
    near = np.exp(-distance / 750)
    side = np.exp(-c.norm(pos[:, :, :3] - pos[i, v, None, :3]) / 600)
    body = vis["actual"][a, k]
    yaw = np.exp(-body / 28)
    direct = np.exp(-body / 10)
    seen = vis["vis"][a, k]
    old = vis["vis"][a, prior]
    rival = angle(face(pos), c.unit(eye(src)[:, None] - eye(pos)))
    fan = np.exp(-rival / 22)
    speed = c.norm(pos[:, :, :3] - before[:, :, :3]) / 60
    closure = (c.norm(before[:, :, :3] - before[i, j, None, :3]) - distance) / 60
    change = ((vis["actual"][a, prior] - body) / 40).clip(-1, 1)

    def stack(*items):
        return np.stack(items, 2).astype(float)

    dist = stack(near, side, np.exp(-distance / 350), speed.clip(0, 1.2), closure.clip(-1, 1))
    pose = stack(yaw, direct, fan, yaw * near, near * fan)
    clear = stack(seen, seen * fan, seen * near, seen * yaw, old, old * yaw)
    motion = stack(change, change * near, change * seen, change * yaw, change * fan)

    def sound(mode):
        shift = prior if mode == "old" else k
        dt = DT[shift, None]
        shot = cue["allshot"][a, shift]
        step = cue["allstep"][a, shift]
        if mode == "peer":
            shot, step = shot[i[:, None], peer], step[i[:, None], peer]
        flash = np.exp(-(dt - shot) / 18)
        noise = np.exp(-(dt - step) / 18)
        assert (shot <= dt).all() and (step <= dt).all()
        return stack(flash, flash * near, flash * fan, flash * seen, flash * yaw), stack(
            noise, noise * near, noise * fan, noise * seen, noise * yaw
        )

    fire, step = sound("actual")
    stale, late = sound("old")
    other, foot = sound("peer")
    moved = seen[i[:, None], peer]
    stale_line = old[i[:, None], peer]
    rotated = stack(moved, moved * fan, moved * near, moved * yaw, stale_line, stale_line * yaw)
    plain = np.concatenate([dist, pose, clear, motion], 2)
    return mask, dict(
        near=dist,
        face=np.concatenate([dist, pose], 2),
        line=np.concatenate([dist, pose, clear], 2),
        movement=plain,
        gun=np.concatenate([plain, fire], 2),
        steps=np.concatenate([plain, step], 2),
        all=np.concatenate([plain, fire, step], 2),
        wrong=np.concatenate([plain, other, foot], 2),
        lag=np.concatenate([plain, stale, late], 2),
        swap=np.concatenate([dist, pose, rotated, motion, fire, step], 2),
    )


def conditional(cv, mask, bank, target):
    # Ridge on differences within each choice set. Renormalize after
    # clipping. All alternatives have equal prior before risk features.
    n = mask.sum(1)
    mean = mask / n[:, None]
    assert (n >= 2).all() and (target <= mask).all()
    pred = {key: np.zeros_like(mean) for key in bank}
    for name, p in bank.items():
        x = (p - (p * mean[:, :, None]).sum(1, keepdims=True)) * mask[:, :, None]
        for train, test in zip(*cv, strict=True):
            if not test.any():
                continue
            a = x[train][mask[train]]
            y = (target[train] - mean[train])[mask[train]]
            coef = np.linalg.solve(a.T @ a + 4 * np.eye(x.shape[2]), a.T @ y)
            q = ((x[test] @ coef) + mean[test]).clip(0.002, 1) * mask[test]
            pred[name][test] = q / q.sum(1, keepdims=True)
        np.testing.assert_allclose(pred[name].sum(1), 1)
    return pred


def names(rows, frame_all, z, frame, roles, vis, cue, y, data, args):
    t = data["first"]
    unique = (data["times"] == t[:, None]).sum(1) == 1
    for lead in (0, 16, 32, 64):
        row = np.flatnonzero(y["pre"] & unique & (t >= lead))
        k = np.searchsorted(DT, t[row] - lead) if lead else np.full(len(row), NOW)
        can = data["focus"][row] & vis["live"][row, k]
        ix = can.sum(1) > 1
        row, k = row[ix], k[ix]
        mask, bank = panel(vis, roles, args, cue, data, row, k)
        target = np.arange(10) == data["who"][row, None]
        delay = t[row] - DT[k]
        if lead:
            assert (delay == lead).all()
        tag = "named" + str(lead)
        inplay = y["alive"][row]
        print("align", tag, len(row), inplay.sum(), np.median(delay))
        for s, cv in ar.groups(frame_all, dict(frame=frame.iloc[row], r=z["r"][row])):
            p = conditional(cv, mask, bank, target)
            c.assess(rows, dict(r=z["r"][row]), frame.iloc[row], s, tag, target, p, ["all", "movement"])
            if s != "strict":
                continue
            who = data["who"][row]
            for name, keep in [
                ("all", np.ones(len(row), bool)),
                ("alive", inplay),
                ("post", ~inplay),
                ("hidden", vis["vis"][row, k, who] == 0),
            ]:
                if keep.sum() < 10:
                    continue
                if name != "all":
                    c.assess(
                        rows,
                        dict(r=z["r"][row[keep]]),
                        frame.iloc[row[keep]],
                        s,
                        tag + "_" + name,
                        target[keep],
                        {key: q[keep] for key, q in p.items()},
                        ["all"],
                    )
                keys = list(p)
                scores = np.column_stack([q.argmax(1) == who for q in p.values()])[keep]
                conf = c.intervals(frame.iloc[row[keep]], np.ones(keep.sum()), scores.astype(float))
                for m, key in enumerate(keys):
                    q = p[key][keep]
                    rows.append(
                        dict(
                            split="identity",
                            scope=name,
                            task=tag,
                            model=key,
                            n=keep.sum(),
                            observed=scores[:, m].mean(),
                            forecast=q.max(1).mean(),
                            positive=scores[:, m].sum(),
                            series_low=conf["series_low"][m],
                            series_high=conf["series_high"][m],
                            lead=np.median(delay[keep]) / 64,
                        )
                    )
                if name == "all":
                    print(tag, dict(zip(keys, scores.mean(0).round(3), strict=True)))


def direct(z, frame, roles, vis, cue, data, args, series, keep, at):
    r, v, j, _, _, _ = roles
    k = np.full(len(keep), np.searchsorted(DT, at))
    mask, features = panel(vis, roles, args, cue, data, keep, k)
    start = d.context(z, roles)[keep]
    a = keep
    b = np.arange(len(keep))
    pose = vis["pos"][a, k]
    live = vis["live"][a, k]
    ours = (v[a, None] // 5 == np.arange(10) // 5) & live
    enemy = live & ~ours
    hp = pose[:, :, 5] / 100
    now = vis["actual"][a, k, v[a]]
    previous = vis["actual"][a, k - 2, v[a]]
    lock = np.exp(-now / 8)
    sight = vis["vis"][a, k, v[a]]
    source_hp = hp[b, j[a]]
    victim_hp = hp[b, v[a]]
    range_ = np.exp(-c.norm(pose[b, v[a], :3] - pose[b, j[a], :3]) / 800)
    victim_eye = np.exp(-angle(face(pose[b, v[a]]), c.unit(eye(pose[b, j[a]]) - eye(pose[b, v[a]]))) / 20)
    released = np.exp(-vis["rotate"][a, k] / 20)
    cooldown = (series["wait"][a, j[a]] - at).clip(0, 64) / 64
    speed = c.norm(pose[b, v[a], :3] - vis["pos"][a, k - 2, v[a], :3]) / 60
    group = np.column_stack(
        [
            ours.sum(1),
            enemy.sum(1),
            (hp * ours).sum(1),
            (hp * enemy).sum(1),
            source_hp,
            victim_hp,
            range_,
            cooldown,
            pose[b, j[a], 8] < 2,
            sight,
            lock,
            lock * sight,
            mask.sum(1),
            victim_eye,
            speed,
            released,
            np.exp(-previous / 8),
        ]
    )
    scene = np.column_stack([start, group])
    cols = {"scene": np.arange(scene.shape[1])}
    support = []
    for key in ["all", "wrong", "lag", "swap"]:
        pool = (features[key] * mask[:, :, None]).max(1)
        offset = scene.shape[1] + sum(h.shape[1] for h in support)
        support.append(pool)
        cols[key] = np.r_[cols["scene"], offset + np.arange(pool.shape[1])]
    for key in ("near", "face", "line", "movement", "gun", "steps"):
        size = features[key].shape[2]
        cols[key] = cols["all"][: scene.shape[1] + size]
    cols["steps"] = np.r_[cols["movement"], cols["all"][-5:]]
    width = features["all"].shape[2]
    assert width == features["movement"].shape[2] + 10
    return np.column_stack([scene, *support]), cols, group, start


def link(cv, y, raw, times, cuts, pressure, base):
    pre = y["pre"]
    alive = y["alive"]
    win = y["win"]
    died = y["death"]
    n = len(win)
    assert np.array_equal(pre, alive | y["post"])
    # Logistic ordering is fit only to earlier training turns. At test
    # integrate over forecast bins. Keep the competing deaths in scoring.
    bins = np.searchsorted(cuts, times).clip(0, len(cuts) - 1)
    gates = np.zeros((n, len(cuts)))
    price = np.zeros((n, 5))
    survival = np.zeros(n)
    conditional = np.zeros(n)
    ordinary = np.zeros(n)
    fatal = np.zeros(n)
    outcomes = np.column_stack([died, alive, y["post"], alive & died])
    cells = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 1], [1, 0, 1, 0]], float)

    def fit(train, target, matrix):
        x = matrix[train].astype(float)
        mu = x.mean(0)
        sd = x.std(0).clip(0.2)
        coef = d.logistic(np.c_[np.ones(train.sum()), (x - mu) / sd], target[train].astype(float), 24)
        slope = coef[1:] / sd
        return coef[0] - mu @ slope, slope

    for train, test in zip(*cv, strict=True):
        if not test.any():
            continue
        observed = train & pre
        future = np.column_stack([pressure, cuts[bins] / 64])
        bias, beta = fit(observed, alive, future)
        gates[test] = expit((bias + pressure[test] @ beta[:-1])[:, None] + beta[-1] * cuts[None, :] / 64)
        bias, beta = fit(observed, alive, pressure)
        conditional[test] = expit(bias + pressure[test] @ beta)
        bias, beta = fit(train, win, base)
        ordinary[test] = expit(bias + base[test] @ beta)
        bias, beta = fit(train, win, np.c_[base, died])
        death = raw["death"]["all"][test]
        line = bias + base[test] @ beta[:-1]
        fatal[test] = (1 - death) * expit(line) + death * expit(line + beta[-1])
        bias, beta = fit(train, win, np.c_[base, outcomes])
        price[test] = expit((bias + base[test] @ beta[:-4])[:, None] + (cells @ beta[-4:])[None])
        survival[test] = (alive[train] & died[train]).sum() / max(alive[train].sum(), 1)
    for key in ("all", "scene", "movement", "wrong", "lag", "swap", "line", "steps", "gun"):
        total = raw["pre"][key]
        cdf = np.column_stack([raw[f"time{tick}"][key] for tick in cuts])
        bins_p = np.diff(np.maximum.accumulate(np.minimum(total[:, None], cdf), 1), axis=1, prepend=0)
        assert np.allclose(bins_p.sum(1), total)
        for tag, gate in [("gate_" + key, gates), ("no_time", conditional[:, None]), ("reverse", gates[:, ::-1])]:
            if key != "all" and tag in ("no_time", "reverse"):
                continue
            q = (bins_p * gate).sum(1)
            raw["alive"][tag] = q
            raw["post"][tag] = total - q
    raw["win"].update(compact=ordinary, death_only=fatal)
    for tag in ("gate_all", "gate_movement", "all", "no_time"):
        p = raw["death"]["all"]
        a = raw["alive"][tag]
        b = raw["post"][tag]
        live = np.minimum(1 - p, a * (1 - survival))
        lost = np.minimum(p, a * survival)
        gone = np.minimum(p - lost, b)
        w = np.column_stack([1 - p - live, p - lost - gone, live, lost, gone])
        assert w.min() > -1e-8 and np.allclose(w.sum(1), 1)
        raw["win"]["priced_" + tag] = (w * price).sum(1)


def model(rows, frame_all, z, frame, roles, vis, cue, y, data, args, o, series, full):
    r, v, j, _, _, _ = roles
    for at in (0, 16, 32):
        k = np.searchsorted(DT, at)
        live = vis["live"][:, k]
        possible = (args["friends"] & live).any(1)
        keep = np.flatnonzero(live[r, v] & live[r, j] & possible & (data["first"] > at) & (o["helper"] > at))
        if at == 0:
            np.testing.assert_array_equal(keep, r)
        x, cols, group, start = direct(z, frame, roles, vis, cue, data, args, series, keep, at)
        times = data["first"][keep]
        cuts = np.arange(32 + at // 32 * 32, 129, 32)
        current = {q: w[keep] for q, w in y.items()}
        for tick in cuts:
            current[f"time{tick}"] = current["pre"] & (times <= tick)
        truth = np.column_stack(list(current.values()))
        sub = frame.iloc[keep]
        subz = dict(r=z["r"][keep])
        print("risk", at, len(keep), int(current["pre"].sum()), int(current["alive"].sum()))
        for split, cv in ar.groups(frame_all, dict(frame=sub, r=subz["r"])):
            pred = ar.fit(x, cols, truth, cv, np.arange(len(keep)))
            raw = {key: {k: w[:, i] for k, w in pred.items()} for i, key in enumerate(current)}
            link(cv, current, raw, times, cuts, group, start)
            for key in ("pre", "alive", "post", "strict", "safe", "late", "wounded", "death", "win"):
                p = raw[key]
                goal = {"alive": "gate_all", "post": "gate_all", "win": "priced_gate_all"}.get(key, "all")
                c.assess(rows, subz, sub, split, key + str(at), current[key], p, [goal])
                if split == "strict":
                    print(
                        "score", at, key, {k: round(float(np.mean((q - current[key]) ** 2)), 6) for k, q in p.items()}
                    )
            if split == "strict":
                service(rows, at, subz, sub, current, raw, times)
                if at == 0:
                    examine(rows, z, frame, roles, vis, cue, y, data, o, raw)
            if not full:
                break


def service(rows, at, subz, sub, y, raw, times):
    for task, key in (("alive", "gate_all"), ("pre", "all"), ("post", "gate_all"), ("alive", "all")):
        p = raw[task][key]
        event = y[task]
        for cut in (0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
            chosen = np.flatnonzero(p >= cut)
            ix = chosen[np.unique(subz["r"][chosen], return_index=True)[1]]
            if len(ix) < 20:
                continue
            good = event[ix]
            t = times[ix[good]] - at
            ci = c.intervals(sub.iloc[ix], np.ones(len(ix)), good[:, None])
            rows.append(
                dict(
                    split="strict",
                    scope="alert",
                    task=task + str(at),
                    cut=cut,
                    model=key,
                    n=len(ix),
                    rounds=len(np.unique(subz["r"])),
                    positive=good.sum(),
                    miss=(~good).sum(),
                    forecast=p[ix].mean(),
                    observed=good.mean(),
                    pre=y["pre"][ix].sum(),
                    alive=y["alive"][ix].sum(),
                    death=y["death"][ix].sum(),
                    win=y["win"][ix].mean(),
                    lead=np.median(t) / 64 if len(t) else None,
                    q25=np.quantile(t, 0.25) / 64 if len(t) else None,
                    series_low=ci["series_low"][0],
                    series_high=ci["series_high"][0],
                    series_n=ci["series_n"][0],
                )
            )
        for b in range(6):
            k = np.digitize(p, [0.01, 0.03, 0.05, 0.1, 0.2]) == b
            if k.sum() < 10:
                continue
            rows.append(
                dict(
                    split="strict",
                    scope="calibrate",
                    task=task + str(at),
                    model=key,
                    cut=b,
                    n=k.sum(),
                    positive=event[k].sum(),
                    forecast=p[k].mean(),
                    observed=event[k].mean(),
                )
            )


def examine(rows, z, frame, roles, vis, cue, y, data, o, raw):
    r, v, j, _, _, _ = roles
    t = data["first"]
    h = data["who"]
    when = np.searchsorted(DT, np.minimum(t, 128))
    early = np.searchsorted(DT, np.minimum(t, 128) - 16)
    f = vis["vis"]
    visible = f[r, when, v] > 0
    shot = cue["shot"][r, h]
    step = cue["step"][r, h]
    before = shot < t
    pre_step = step < t
    held = y["alive"] & visible
    ping = y["alive"] & before
    on = (f[r, :, v] > 0) | (DT[None, :] < 0) | (DT[None, :] > t[:, None])
    continuous = held & on.all(1)
    lagged = continuous & (shot + 8 <= t) & (o["self"] > t)
    both = y["alive"] & visible & before
    quiet = y["alive"] & ~before & ~pre_step
    untied = (data["times"] == t[:, None]).sum(1) == 1
    aim = vis["actual"][r, when, h]
    initial = vis["actual"][r, NOW, h]
    shot_gap = t - cue["allshot"][r, early, h]
    close = c.norm(vis["pos"][r, early, h, :3] - vis["source"][r, early, :3]) <= 1100
    step_gap = t - cue["allstep"][r, early, h]
    masks = dict(
        turn=y["turn"],
        pre=y["pre"],
        post=y["post"],
        alive=y["alive"],
        held=held,
        both=both,
        continuous=continuous,
        continuous_fire=continuous & before,
        lagged_fire=lagged,
        blocked=y["alive"] & ~visible,
        shot=ping,
        quiet=quiet,
        after=y["taken"],
        alive_unique=y["alive"] & untied,
        strict=y["strict"],
        sustained=y["sustain"],
        before_repeat=y["before"],
        late=y["late"],
        safe=y["safe"],
        no_return=y["alive"] & ~y["reply"],
        fresh=ping & (shot_gap <= 32),
        first=y["alive"] & np.isin(r, np.unique(z["r"], return_index=True)[1]),
    )
    for name, m in masks.items():
        if not m.any():
            continue
        n = m.sum()
        ci = c.intervals(frame.iloc[m], np.ones(n), y["win"][m, None]) if n >= 15 else None
        rows.append(
            dict(
                split="observed",
                scope="reaction",
                task=name,
                model="switch",
                n=n,
                rounds=len(np.unique(z["r"][m])),
                shot=before[m].sum(),
                step=pre_step[m].sum(),
                recent=(shot_gap[m] <= 32).sum(),
                nearstep=((step_gap <= 32) & close)[m].sum(),
                prior_view=(f[r, early, h][m] > 0).sum(),
                visible=visible[m].sum(),
                death=y["death"][m].sum(),
                earlier=y["before"][m].sum(),
                hurt=y["cost"][m].sum(),
                switch_hit=y["wounded"][m].sum(),
                reply=y["reply"][m].sum(),
                trade=y["trade"][m].sum(),
                win=y["win"][m].mean(),
                forecast=raw["win"]["compact"][m].mean(),
                lead=np.median(t[m]) / 64,
                median_initial=np.median(initial[m]),
                median_final=np.median(aim[m]),
                series_low=ci["series_low"][0] if ci else None,
                series_high=ci["series_high"][0] if ci else None,
            )
        )
    for name, m in {
        **{
            key: masks[key]
            for key in ("held", "both", "shot", "quiet", "post", "fresh", "continuous_fire", "lagged_fire")
        },
        "would_miss": ~y["turn"],
        "attacked": y["wounded"],
    }.items():
        if not m.any():
            continue
        p = raw["alive"]["gate_all"] if name != "post" else raw["post"]["gate_all"]
        i = np.flatnonzero(m)[p[m].argmax()]
        a = frame.iloc[i]
        print(
            "case",
            name,
            a.pair,
            a["map"],
            a["round"],
            z["tick"][i],
            "A V H",
            j[i],
            v[i],
            h[i] if y["turn"][i] else -1,
            "p",
            round(p[i], 4),
            "t",
            t[i],
            "yaw",
            round(float(initial[i]), 1),
            round(float(aim[i]), 1),
            "rotate",
            round(float(vis["rotate"][i, when[i]]), 1),
            "view",
            bool(visible[i]),
            "shot",
            shot[i],
            "step",
            step[i],
            "died",
            o["victim"][i],
            "reply",
            o["helper"][i],
            "hurt",
            cue["harm"][i, h[i]],
            "win",
            y["win"][i],
        )


def main(full=False):
    start = time.monotonic()
    frame_all, z, frame, roles, vis, cue, y, data, info, series, args, o, f, masks = gather()
    rows = []
    names(rows, frame_all, z, frame, roles, vis, cue, y, data, args)
    model(rows, frame_all, z, frame, roles, vis, cue, y, data, args, o, series, full)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")
    print("time", round(time.monotonic() - start, 1))


if __name__ == "__main__":
    main(True)
