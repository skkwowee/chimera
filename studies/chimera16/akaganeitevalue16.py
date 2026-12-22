"""Akaganeite. Project a runner into cover and test slowing and turning.

Development only. Add to Ferberite Course at the same Aragonite wound
+2s preplant pauses. Keep the same team/event/map, team/event and
map exclusion refits. Exploratory choice after screening over a thousand
correlated geometries, movement features, roles, masks and weights.
Paired series intervals hold fits fixed and omit selection and refit
uncertainty. Pauses overlap. First keeps the first eligible pause per
round in each subset. Equal gives each round unit total weight.
Omit drops a map without further refitting.

For every qualifying surviving killer at a pause, use Ferberite's
strictly pre-kill velocity and first full post-kill quarter origin.
Project each current survivor over the elapsed quarters, holding
starting elevation and stance. Stop uses the first static triangle
hit minus 14 units across eye, torso and both shoulder probes. When
obstructed, Fan chooses the largest clear travel times heading cosine
plus .15 times travel, among 15 degree offsets to either side up to
90 degrees. Slide first moves to Stop and repeats Fan with remaining
travel. Scaled halves Fan's displacement. Shrink halves Linear's.
These proxies ignore ramps, jumps, acceleration, dynamic collisions
and route legality. Geometry rows give mean squared horizontal endpoint
error in units squared. Average uniformly over surviving slots within
each qualifying killer, then across killer-pause pairs. This is a
retrospective trajectory check conditional on roster and elapsed
time. Wall requires Stop truncation above 16 units. Back uses reverse
clearance. Project rows substitute projected displacement into both
Course movement terms at the reading. Keep the original flash flag.

Brace adds Slow_path and Pivot_enemy corrections to T log odds.
For each eligible killer, Slow_path credits every surviving slot
whose HP did not fall since the origin and whose current duck amount
is at most .25. Require no incoming eye to head or chest line at
either current or Slide endpoint, freezing current rival eyes, current
smoke ellipsoids and positive rival flash-duration masks. Use .5 times
Hausmannite site weight times the decline in speed from incoming net
speed to quarter-sampled path length per second, divided by 220 and
clipped to [0,1.2]. Shield uses net displacement for both speeds.
Pivot_enemy credits surviving opponents of the killer whose HP fell
since the origin. Use half of one minus cosine between incoming and
realized motion, times net post speed divided by 220 clipped to [0,1.2].
For stationary input, cosine is zero. Sum T minus CT across qualifying
killers. Changes in direction can precede damage. After_hit restricts
that term to full quarters after the latest opposing gun injury.
Wrong controls rotate the named component among surviving teammates.

Episode retains the first eligible reading per round, latest eligible
killer and kill tick. First_paired further requires one qualifying
killer aged at most one second. Wall and hit slices require any eligible
movement truncation or HP decline. Advantage tilts held five-second loss
counts by exp(increment times sign of CT minus T losses) and reports
summed Brier on three outcomes. Shift orients the first crossing per
round toward the gaining side. Switch requires a favorite change.
Lead is median time to the first unique opposing gun kill within two
seconds when present. Traded counts returns on the shooter within
1.5 seconds. Ahead and behind mean fewer or more losses in five seconds.
Subsequent outcomes only serve as labels. Set BRAUNITE_CACHE to the
local forecasts. Demo proxies do not establish perception or causation.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from ferberitevalue16 import (
    IDS,
    OUT,
    PRIOR,
    SIGN,
    STAGE,
    align,
    assess,
    bank,
    build,
    courses,
    development,
    equal,
    frames,
    gather,
    labels,
    lanes,
    moments,
    norm,
    perturb,
    rotate,
    sample,
    signals,
)
from ramsdellitevalue16 import history
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured

FILE = OUT / "akaganeitevalue.csv"


def unit(x):
    return x / norm(x).clip(0.001)[..., None]


def room(scene, o, u, s):
    # Probes at torso and head with shoulder clearance.
    f = unit(u)
    d = np.c_[f, np.zeros(len(f))]
    b = np.c_[-f[:, 1], f[:, 0], np.zeros(len(f))]
    start = o.copy()
    start[:, 2] += 33 - 8 * s
    top = start.copy()
    top[:, 2] += 25 - 8 * s

    def trace(pos):
        return scene.run(np.ascontiguousarray(pos, dtype="f"), np.ascontiguousarray(d, dtype="f"), query="DISTANCE")

    return (np.minimum.reduce([trace(base) for base in [top, start + 12 * b, start - 12 * b, start]]) - 14).clip(
        0, 1500
    )


def choose(scene, o, u, s, budget):
    angle = np.deg2rad(np.array([0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90, -90]))
    perp = np.stack([-u[:, 1], u[:, 0]], 1)
    direction = u[:, None] * np.cos(angle)[None, :, None] + perp[:, None] * np.sin(angle)[None, :, None]
    repeat = len(angle)
    reach = room(scene, np.repeat(o, repeat, axis=0), direction.reshape(-1, 2), np.repeat(s, repeat))
    length = np.minimum(budget[:, None], reach.reshape(-1, repeat))
    rank = length * (np.cos(angle) + 0.15)
    i = rank.argmax(1)
    return (length[:, :, None] * direction)[np.arange(len(o)), i]


def clips(frame, live, x, raw, cur):
    smoke = clouds(frame)
    out = {tag: np.zeros((*live.shape, 5)) for tag in ["start", "now", "stop", "fan", "slide", "raw"]}
    rivals = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    stop = raw.copy()
    fan = raw.copy()
    slide = raw.copy()
    reverse = raw.copy()
    for m, ix in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{m}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a, j = np.where(live[ix] & (norm(raw[ix]) > 0.01))
        u = ix[a]
        o = x[u, j, :3]
        s = x[u, j, 11]
        v = raw[u, j]
        f = unit(v)
        distance = norm(v)
        reach = room(scene, o, f, s)
        stopped = np.minimum(distance, reach)
        stop[u, j] = f * stopped[:, None]
        reverse[u, j] = f * np.minimum(distance, room(scene, o, -f, s))[:, None]
        b = stopped < distance
        fan[u[b], j[b]] = choose(scene, o[b], f[b], s[b], distance[b])
        wall = o[b].copy()
        wall[:, :2] += stop[u[b], j[b]]
        slide[u[b], j[b]] = stop[u[b], j[b]] + choose(scene, wall, f[b], s[b], distance[b] - stopped[b])
        ii, k, j = np.where(rivals & live[ix, :, None] & live[ix, None])
        u = ix[ii]
        src = cur[u, k, :3].copy()
        src[:, 2] += 64 - 18 * cur[u, k, 11]
        theta = np.deg2rad(cur[u, k, 3])
        yaw = np.stack([np.cos(theta), np.sin(theta)], 1)
        for key, v in dict(start=None, now=None, stop=stop, fan=fan, slide=slide, raw=raw).items():
            target = cur if key == "now" else x
            dst = target[u, j, :3].copy()
            dst[:, 2] += 45 - 14 * target[u, j, 11]
            if v is not None:
                dst[:, :2] += v[u, j]
            top = dst.copy()
            top[:, 2] += 19 - 4 * target[u, j, 11]
            raw_ray = clear(scene, src, dst) | clear(scene, src, top)
            air = ~obscured(smoke, u, src, dst)
            lit = cur[u, k, 14] <= 0
            active = raw_ray & air & lit
            angle = (unit(dst[:, :2] - src[:, :2]) * yaw).sum(1)
            ready = active * (0.4 * (angle > 0.64) + 0.3 * (angle > 0.94) + 0.3 * (angle > 0.99))
            np.maximum.at(out[key], (u, j), np.stack([raw_ray, active, ready, raw_ray & lit, raw_ray & air], 1))
        del mesh, scene, tri
    for v in (stop, fan, slide, reverse):
        assert np.all(norm(v) <= norm(raw) + 1e-6)
    return stop, fan, slide, reverse, out


def moves(z, frame, data, course):
    r, j, h, age, ally, enemy, net, near, far, quiet, outward, stranded = data
    _, _, _, _, valid, flash, speed, final, _, close, close_v, lost, _ = course
    live = z["live"][r]
    i = np.arange(10)
    leader = j[:, None] == i
    own = ally | leader
    pre = age // 16 + 1
    width = np.where(pre == 9, 1, 2)
    x = frames(z, r, 16 * np.stack([h * 0, h, pre, pre + width], 1))
    now, initial, before, old = x[:, :, :, :2].transpose(1, 0, 2, 3)
    raw = (before - old) * (h / width)[:, None, None]
    scale = h[:, None] * 55
    np.testing.assert_allclose(speed, norm(raw) / scale, atol=1e-7)
    delta = now - initial
    stop, fan, slide, back, view = clips(
        frame.iloc[r].assign(seconds=z["sec"][r]).reset_index(drop=True), live, x[:, 1], raw, x[:, 0]
    )
    other = live[:, None] & (i[:, None] // 5 != i // 5)

    def dist(v):
        return (norm((initial + v)[:, :, None] - initial[:, None]) * other).sum(2) / other.sum(2) / 220

    def advance(v):
        return (dist(0) - dist(v)).clip(0, 2)

    np.testing.assert_allclose(advance(raw), close_v, atol=1e-6)
    s0 = norm(stop) / scale
    sf = norm(fan) / scale
    ss = norm(slide) / scale
    blocked = norm(raw - stop) > 16
    hurt = x[:, 1, :, 5] > x[:, 0, :, 5]

    def guarded(tag="slide", k=1):
        return 1.0 - np.maximum(view["now"][:, :, k], view[tag][:, :, k])

    safe = guarded()
    peer = rotate(live)
    a = np.arange(len(live))[:, None]
    stand = x[:, 0, :, 11] <= 0.25
    amount = 0.5 * lost * near * ~hurt * stand
    shield = amount * safe

    def add(v):
        return np.bincount(r, weights=v * valid, minlength=len(z["r"]))

    def sum_side(v, m=live):
        return add((v * m) @ SIGN)

    vals = dict(shield=sum_side(shield))
    for key in ("start", "now", "stop", "fan", "raw"):
        vals["ray_" + key] = sum_side(amount * guarded(key))
    for key, k in dict(static=0, aim=2, no_smoke=3, no_flash=4).items():
        vals["ray_" + key] = sum_side(amount * guarded(k=k))
    cos = ((unit(raw) * unit(delta)).sum(2)).clip(-1, 1)
    turn = 0.5 * (1 - cos) * final.clip(0, 1.2)
    # Full path speeds to separate stopping from turning.
    past, _ = align(z)
    after = norm(np.diff(past[r], axis=1)) / 55
    route = (after * (np.arange(8)[None, :, None] < h[:, None, None])).sum(1) / h[:, None]
    angle = (route - final).clip(0, 1.2)
    controls = dict(
        hit=lost * hurt,
        crouch=lost * ~stand,
        any=lost,
        role=lost * ~hurt * stand * (own + 0.6 * enemy),
        ally=lost * ~hurt * stand * ally,
        men=lost * ~hurt * stand * own,
        foe=lost * ~hurt * stand * enemy,
        walls=lost * ~hurt * stand * blocked,
        open=lost * ~hurt * stand * ~blocked,
        wall=lost * blocked,
        posture=lost * stand,
        wrong=lost[a, peer] * ~hurt * stand,
        old=lost * ~hurt * (x[:, 1, :, 11] <= 0.25),
        ago=lost * (x[:, 2, :, 5] == x[:, 1, :, 5]) * stand,
        benefit=lost * ~hurt * stand * (1 + 0.5 * blocked),
        tag=lost * ~hurt[a, peer] * stand,
        pre=0.4 * speed * ~hurt * stand,
        post=0.4 * (1 - final.clip(0, 1)) * ~hurt * stand,
        fan=(sf - final).clip(0, 1.2) * ~hurt * stand,
        slide=(ss - final).clip(0, 1.2) * ~hurt * stand,
        stop=(s0 - final).clip(0, 1.2) * ~hurt * stand,
        corner=angle * ~hurt * stand,
        path=(speed - route).clip(0, 1.2) * ~hurt * stand,
        reverse=(final - speed).clip(0, 1.2) * ~hurt * stand,
    )
    for k, slow in controls.items():
        vals["slow_" + k] = sum_side(0.5 * slow * near * safe)
    vals.update(
        no_ray=sum_side(amount),
        free=sum_side(0.5 * lost * near * ~hurt),
        solo=sum_side(0.5 * lost * near),
        wrong_site=sum_side(0.5 * lost * far * ~hurt * stand * safe),
        wrong_ray=sum_side(amount * safe[a, peer]),
        loose=sum_side(0.5 * lost * near * ~hurt * safe),
        early=sum_side(shield * (h[:, None] < 4)),
        late=sum_side(shield * (h[:, None] >= 4)),
        half=0.5 * vals["shield"],
        double=2 * vals["shield"],
        opposite=-vals["shield"],
        exposed=sum_side(amount * (1 - safe)),
    )
    for key, mask in dict(enemy=enemy, own=own, all=live).items():
        twist = sum_side(turn * hurt, mask)
        vals["pivot_" + key] = twist
        vals["plus_" + key] = vals["shield"] + twist
    brake = 0.5 * (speed - route).clip(0, 1.2) * near * ~hurt * stand
    slowed = brake * safe
    pivot = turn * hurt * enemy
    move = sum_side(pivot)
    vals["brace"] = sum_side(slowed) + move
    for k, v in dict(
        walk=turn * (speed > 0.1),
        standing=turn * (speed <= 0.1),
        scale=0.25 * final.clip(0, 1.2),
        flat=0.1 + turn * 0,
        reverse=0.5 * (1 + cos) * final.clip(0, 1.2),
        rotated=turn[a, peer],
        back=turn * blocked,
        clear=turn * ~blocked,
        wrong=turn,
        half=0.5 * turn,
    ).items():
        injury = hurt if k != "wrong" else hurt[a, peer]
        vals["turn_" + k] = sum_side(slowed + v * injury * enemy)
    for key, term in dict(
        no_ray=brake,
        wrong_ray=brake * safe[a, peer],
        wrong_brake=0.5 * (speed - route).clip(0, 1.2)[a, peer] * near * ~hurt * stand * safe,
        naked=brake * guarded(k=0),
        no_smoke=brake * guarded(k=3),
        no_flash=brake * guarded(k=4),
        stop=brake * guarded("stop"),
        fan=brake * guarded("fan"),
        linear=brake * guarded("raw"),
        now=brake * guarded("now"),
        corner=slowed * blocked,
        open=slowed * ~blocked,
        extra=slowed * 1.5,
        hidden=slowed * quiet,
        wrong_site=0.5 * (speed - route).clip(0, 1.2) * far * ~hurt * stand * safe,
    ).items():
        vals["brace_" + key] = move + sum_side(term)
    vals.update(reverse=-vals["brace"], mild=0.5 * vals["brace"], boost=1.5 * vals["brace"])
    # Strict timing control. Only displacement after the latest gun hit.
    lag = history(z)[0].min(1)[r]
    tagged = (lag < h[:, None] * 16) & hurt & enemy
    width = (lag // 16).clip(1, 8)
    post = now - past[r[:, None], width, i]
    offset = (unit(raw) * unit(post)).sum(2).clip(-1, 1)
    val = 0.5 * (1 - offset) * (norm(post) / (55 * width)).clip(0, 1.2)
    vals["after_hit"] = sum_side(slowed + val * tagged * (lag >= 16))
    vals["whole_hit"] = sum_side(slowed + turn * tagged * (lag >= 16))

    # Replace the two movement terms in Course with projections.
    def compare(v):
        speedloss = (speed - norm(v) / scale).clip(0, 1.2)
        price = 0.15 * (speedloss - lost) + 0.5 * (advance(v) - close) * near
        return -sum_side(price * (own + 0.6 * enemy))

    for key, v in dict(
        stop=stop, slide=slide, fan=fan, linear=raw, back=back, shrink=0.5 * raw, scaled=0.5 * fan
    ).items():
        vals["project_" + key] = compare(v)
    print(
        "pool",
        live.sum(),
        (live & hurt).sum(),
        (live & blocked).sum(),
        (live & (shield > 0)).sum(),
        (enemy & hurt & (turn > 0)).sum(),
    )
    paths = dict(
        stop=stop,
        slide=slide,
        fan=fan,
        back=back,
        linear=raw,
        shrink=0.5 * raw,
        scaled=0.5 * fan,
        hold=np.zeros_like(raw),
        wrong=raw[a, peer],
    )
    info = (r, j, h, age, valid, blocked, hurt, delta, paths, slowed, pivot, speed, route)
    return vals, info


def endpoints(rows, z, frame, info):
    r, j, h, age, valid, blocked, hurt, delta, paths, *_ = info
    live = z["live"][r] & valid[:, None]
    for tag, slots in dict(
        all=live, wall=live & blocked, free=live & ~blocked, injured=live & hurt, clean=live & ~hurt
    ).items():
        m = slots.any(1)
        w = (slots[m] / np.sqrt(slots[m].sum(1, keepdims=True)))[:, :, None]
        assess(
            rows,
            dict(r=z["r"][r[m]]),
            frame.iloc[r[m]],
            "geometry",
            "xy_" + tag,
            delta[m] * w,
            {k: v[m] * w for k, v in paths.items()},
            ["slide", "stop", "scaled"],
        )


def advantage(rows, z, frame, s, idx, delta):
    q = gather(STAGE, z, s)["first"][:, :36]
    count = np.arange(36)
    direction = np.sign(count % 6 - count // 6)
    column = np.eye(3)[1 + direction]
    pred = {"original": q @ column}
    for name in ("brace", "pivot_enemy", "slow_path", "mild", "reverse"):
        tilt = q * np.exp(delta[name][:, None] * direction)
        tilt /= tilt.sum(1, keepdims=True)
        pred[name] = tilt @ column
    assess(rows, z, frame, s, "advantage", column[IDS[idx]], pred, ["brace"])
    return pred["original"]


def examples(rows, z, frame, pred, data, idx, law):
    old = pred["course"]
    q = pred["brace"]
    r, j, h, age, valid, blocked, hurt, delta, paths, slowed, pivot, speed, route = data
    y = z["win"]
    adv = np.sign(IDS[idx] % 6 - IDS[idx] // 6)
    turned = (q >= 0.5) != (old >= 0.5)
    for task, cut in [("win", x) for x in (0.01, 0.025, 0.05, 0.075)] + [
        ("switch", 0.0),
        ("switch", 0.05),
        ("favorite", 0.025),
    ]:
        pick = abs(q - old) >= cut
        if task == "switch":
            pick &= turned
        if task == "favorite":
            pick &= (q > 0.5) == (q > old)
        keep = np.flatnonzero(pick)
        ix = keep[np.unique(z["r"][keep], return_index=True)[1]]
        if not len(ix):
            continue
        up = q[ix] > old[ix]
        hit = up == y[ix]
        price = np.where(up, q[ix], 1 - q[ix])
        prior = np.where(up, old[ix], 1 - old[ix])
        good = adv[ix] * np.where(up, 1, -1)
        lag = z["kill_lag"][ix]
        lead = lag <= 128
        rows.append(
            dict(
                split="strict",
                scope="shift",
                task=task,
                model="brace",
                ref="course",
                cut=cut,
                n=len(ix),
                rounds=len(np.unique(z["r"])),
                hits=hit.sum(),
                miss=(~hit).sum(),
                next_kill=lead.sum(),
                traded=z["trade"][ix].sum(),
                lead_median=np.median(lag[lead]) / 64 if lead.any() else None,
                forecast=price.mean(),
                prior=prior.mean(),
                observed=hit.mean(),
                gain=((prior - hit) ** 2 - (price - hit) ** 2).mean(),
                ahead=(good > 0).sum(),
                behind=(good < 0).sum(),
                expected_ahead=law[ix, np.where(up, 2, 0)].sum(),
                expected_behind=law[ix, np.where(up, 0, 2)].sum(),
            )
        )
        if cut != 0.025 or task != "win":
            continue
        for yes in [True, False]:
            for lead in [True, False]:
                ids = ix[(hit == yes) & (up == lead) & (np.bincount(r, minlength=len(y))[ix] == 1)]
                if not len(ids):
                    continue
                u = ids[np.argmax(abs(q[ids] - old[ids]))]
                a = frame.iloc[u]
                b = np.flatnonzero(r == u)[0]
                live = np.flatnonzero(z["live"][u])
                print(
                    "case",
                    a.pair,
                    a["map"],
                    a["round"],
                    z["tick"][u],
                    "Course",
                    old[u],
                    "Brace",
                    q[u],
                    "T win",
                    y[u],
                    "live",
                    live,
                    "killer",
                    j[b],
                    "age",
                    age[b],
                    "seconds",
                    h[b] / 4,
                    "blocked",
                    np.flatnonzero(blocked[b] & z["live"][u]),
                    "hurt",
                    np.flatnonzero(hurt[b] & z["live"][u]),
                    "in",
                    (220 * speed[b, live]).round(),
                    "post",
                    (220 * route[b, live]).round(),
                    "brake",
                    slowed[b, live].round(3),
                    "turn",
                    pivot[b, live].round(3),
                    "first",
                    z["src"][u],
                    z["dst"][u],
                    z["kill_lag"][u],
                    z["trade"][u],
                )


def main():
    start = time.monotonic()
    z = sample()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    old, _, trace, missing = build(z)
    mesh = bank(z, frame)
    details = lanes(z, mesh)
    opts, _ = signals(z, mesh, details)
    y = z["win"]
    reset, masks, data, _ = moments(z, trace, missing)
    prev, _, details = courses(z, data)
    vals, info = moves(z, frame, data, details)
    r, j, h, age, valid, blocked, hurt, *_ = info
    print("features", round(time.monotonic() - start, 1), len(vals), valid.mean())
    rows = []
    endpoints(rows, z, frame, info)
    idx, _ = labels(z)
    episode = masks["episode"]

    def readings(mask):
        return np.bincount(r, weights=(mask & z["live"][r]).any(1), minlength=len(y)) > 0

    wall = readings(blocked)
    tag = readings(hurt)
    masks.update(wall=episode & wall, free=episode & ~wall, hit=episode & tag, no_hit=episode & ~tag)
    for s in ("strict", "teams", "maps"):
        pair = gather(PRIOR, z, s)["pair"]
        guard = perturb(pair, opts["guard"])
        split = perturb(guard, old["split"])
        prior = perturb(split, reset["reset"])
        base = perturb(prior, prev["course"])
        if s == "strict":
            np.testing.assert_allclose(np.mean((y - base) ** 2), 0.1256958306, atol=1e-9, rtol=0)
        pred = {k: perturb(base, v) for k, v in vals.items()}
        pred.update(course=base, reset=prior, split=split, no_course=perturb(prior, vals["brace"]))
        np.testing.assert_allclose(pred["project_linear"], perturb(prior, prev["linear"]), atol=1e-6)
        assert not vals["brace"][~masks["support"]].any()
        assess(rows, z, frame, s, "win", y, pred, ["brace"])
        equal(rows, z, frame, s, pred, "brace")
        comparison = {
            k: pred[k]
            for k in (
                "project_linear",
                "project_scaled",
                "project_shrink",
                "project_slide",
                "course",
                "project_fan",
                "project_stop",
            )
        }
        assess(rows, z, frame, s, "projection", y, comparison, ["project_scaled", "course"])
        timing = {k: pred[k] for k in ("after_hit", "whole_hit", "slow_path", "brace")}
        assess(rows, z, frame, s, "timing", y, timing, ["after_hit"])
        if s == "strict":
            for name in sorted(frame["map"].unique()):
                m = frame["map"].to_numpy() != name
                assess(
                    rows,
                    dict(r=z["r"][m]),
                    frame.iloc[m],
                    s,
                    "omit_" + name,
                    y[m],
                    {k: pred[k][m] for k in ["brace", "course", "slow_path"]},
                    ["brace"],
                )
        for task, mask in masks.items():
            keys = [
                "brace",
                "course",
                "slow_path",
                "pivot_enemy",
                "turn_rotated",
                "turn_walk",
                "brace_wrong_brake",
                "brace_wrong_ray",
                "brace_linear",
                "brace_no_ray",
                "project_slide",
            ]
            assess(
                rows,
                dict(r=z["r"][mask]),
                frame.iloc[mask],
                s,
                task,
                y[mask],
                {k: pred[k][mask] for k in keys},
                ["brace"],
            )
        law = advantage(rows, z, frame, s, idx, vals)
        if s == "strict":
            examples(rows, z, frame, pred, info, idx, law)
        print(
            s, round(time.monotonic() - start, 1), {k: round(float(((p - y) ** 2).mean()), 7) for k, p in pred.items()}
        )
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
