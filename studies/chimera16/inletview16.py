"""After potential steps, does moving into new angles predict a gun exchange?

Development only. Same clock as reefview16. Start with a quiet player
(no shot, HP decline or enemy in sampled own view during last second)
at an ordinary preplant pause. Require anonymous step activity in range
during last half second in a 125 ms bin with no friendly counterpart.
The forecast is made 32 ticks after that pause. Require the observer
still alive with time on the clock, no new HP loss or discharge by them
during those ticks. No restriction on interim plant. Frozen history,
current and earlier observer and ally telemetry, map only. No enemy
coordinates, actor identities or future events enter the predictors.
Steps cannot establish hearing. Cue timing is frozen at the pause.

Targets include the first direction of strict opposing gun damage
in the 96 ticks after forecast (ties count as neither). Clean requires
outgoing first and no death. Early endings count as negatives. Fit on
all eligible clocks excluding test teams, tournament and map. Report
pointwise series bootstrap intervals with forecasts fixed.

Opening. Project 13 horizontal rays at 58 units above the observer
and test the SAME points, 300 to 1500 units along each ray, from the
earlier and later pose. Newly clear means previously blocked by static
map geometry. Ignore pitch, stance, transient obstacles and whether any
of these points is occupied or accessible. Front requires such a point
at 600, 1000 or 1500 along any ray within five degrees of final facing.
Wide requires a currently clear front point regardless of prior state.
Late uses the last quarter second, early the preceding quarter, previous
the half second ending at pause. Fixed uses the observer's old yaw.
Back and reverse turn observer yaw by 180 degrees. Sideways requires
>=40 units net displacement in the update with lateral component larger
than longitudinal relative to final gaze. Hold requires <20 degree turn.
Cover requires an ally alive, <=1500 from a point, yaw within 20 degrees
and an unobstructed static line to it. Wrong turns ally yaw 180 degrees.

Models. Motion adds physical displacement and heading controls to
reefview16 actual. Lane includes its center-ray change. Static includes
lane plus current openness. Gain adds new points to static. Cover and
wrong add teammate sight proxies to gain. Point adds only four terms to
motion (front gained, fraction gained, 300-unit gain and lateral motion
interaction). Aimed freezes yaw, mirrored looks behind, visible uses
current openness. Recent and old replace the interval with last or
preceding quarter. Recent_control adds last quarter to lane.
Recent_visible adds last quarter to visible. Back_visible adds a rear
half-second block. Shrunk increases the penalty ninefold. Net means
outgoing first minus incoming first. Mse rows use differences of clipped
probabilities, shrunk rows compare signed regression (net) and difference.
Net_kill subtracts death from any enemy kill. Conditional fits a compact
direction model only among actual contacts. Positive gain favors model.

Matched contrasts compare different rounds of same demo and side without
replacement by greedy nearest distance on pose, motion, phase, readiness
and activity. Both have an open frontal point (cover variants compare
coverage within openings). Require <=35 seconds clock difference,
<=50 displacement difference and <=30 degrees difference in turn size.
Except line, also require <=650 units and <=55 degrees separation.
Tight requires same readiness, <=350 units, <=30 degrees, <=20 seconds,
<=30 displacement difference. Half restricts to same regulation half.
Slot additionally requires same roster slot. Timing controls may
overlap. These estimates only partially account for game context.
Rate and other are group means. Estimated and expected gaps use gain and
static respectively. Gain column is observed paired difference.

Observed rows use gain model forecasts compared to static. Gain column
is observed minus static. Alert takes first eligible clock per player-
round per rule. Both requires sideways and a late opening, cross uses
a whole half second. Mid requires front and peripheral openings.
Delayed requires a contact at least 32 ticks after forecast. Alert gain
is signed first-hit rate. Calibration gain is observed minus predicted
in each bin, scope giving inclusive lower bounds. Models fit development
data only. No validation, confirmation or causal claims.
"""

import numpy as np
import pandas as pd
from bayview16 import fit, future, wrap
from coveview16 import design
from defuseaudit16 import round_limits
from forkangle16 import Angles
from history16 import OUT, development
from reefview16 import events, risk, targets
from rotateroute16 import bootstrap
from sight16 import clear

ANGLES = np.array([-90, -60, -35, -20, -10, -5, 0, 5, 10, 20, 35, 60, 90])
DEPTH = np.array([300, 600, 1000, 1500])


def field(scene, start, end, yaw, allies=None):
    angle = np.deg2rad(yaw[:, None] + ANGLES)
    unit = np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], 2)
    head = end[:, :3] + [0, 0, 58]
    points = head[:, None, None, :] + unit[:, :, None, :] * DEPTH[None, None, :, None]

    def line(x):
        eyes = x[:, :3] + [0, 0, 58]
        orig = np.broadcast_to(eyes[:, None, None, :], points.shape)
        return clear(scene, orig.reshape(-1, 3), points.reshape(-1, 3)).reshape(points.shape[:-1])

    have = line(end)
    gain = have & ~line(start)
    if allies is None:
        return gain
    shield = np.zeros_like(gain)
    reverse = np.zeros_like(gain)
    for mate in allies.transpose(1, 0, 2):
        dx = points[..., 0] - mate[:, 0, None, None]
        dy = points[..., 1] - mate[:, 1, None, None]
        diff = abs(wrap(np.rad2deg(np.arctan2(dy, dx)) - mate[:, 3, None, None]))
        ok = (mate[:, 4, None, None] > 0) & (dx * dx + dy * dy <= 1500**2) & line(mate)
        shield |= ok & (diff <= 20)
        reverse |= ok & (diff >= 160)
    return have, gain, shield, reverse


def geometry(d, t, past, old, mid, end, ally):
    r = t["r"]
    out = np.zeros((9, len(r), len(ANGLES), len(DEPTH)), bool)
    for name, ix in d.groupby("map").indices.items():
        k = np.flatnonzero(np.isin(r, ix))
        scene = Angles(name, None)
        a, b, c, z = past[k], old[k], mid[k], end[k]
        out[:4, k] = np.stack(field(scene.scene, b, z, z[:, 3], ally[k]))
        for j, (start, stop, heading) in enumerate(
            [(b, z, b[:, 3]), (b, z, z[:, 3] + 180), (a, b, b[:, 3]), (c, z, z[:, 3]), (b, c, c[:, 3])], 4
        ):
            out[j, k] = field(scene.scene, start, stop, heading)
        del scene
    return out


def prepare():
    d, h = development()[:2]
    hits, shots = events(d)
    after, _ = future(d, h)
    pre = np.flatnonzero(~h[:, -1, :, 13].any(1))
    past = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[pre, -5:-1:2][:, :, :, [0, 1, 2, 3, 5]]
    t, base, forms = design(d, h)
    r, i = t["r"], t["i"]
    pos = np.searchsorted(pre, r)
    ok = (
        t["quiet"]
        & t["step_now"]
        & (round_limits(d)[r] > 32)
        & (after[pos, 1, i, 4] == h[r, -1, i, 5])
        & ~shots[r, :, i].any(1)
    )
    t = {k: v[ok] for k, v in t.items() if v.shape == r.shape}
    r, i = t["r"], t["i"]
    pos = pos[ok]
    x, (plans, small) = risk(d, h, pre, past, after, shots, t, base[ok], forms)
    assert t["still"].all()
    del base
    j = 5 * (i // 5)[:, None] + (i[:, None] + np.arange(1, 5)) % 5
    ally = after[pos[:, None], 1, j]
    old = h[r, -1, i][:, [0, 1, 2, 3, 5]]
    a, b, c = past[pos, 0, i], after[pos, 0, i], after[pos, 1, i]
    have, gain, cover, wrong, fixed, reverse, prior, late, early = geometry(d, t, a, old, b, c, ally)
    delta = c[:, :2] - old[:, :2]
    heading = np.deg2rad(c[:, 3])
    speed = np.linalg.norm(delta, axis=1)
    along = delta[:, 0] * np.cos(heading) + delta[:, 1] * np.sin(heading)
    side = delta[:, 1] * np.cos(heading) - delta[:, 0] * np.sin(heading)
    yaw = abs(wrap(c[:, 3] - old[:, 3]))
    walk = speed >= 40
    sideways = (abs(side) > abs(along)) & walk
    front = abs(ANGLES) <= 5

    def center(v):
        return v[:, front, 1:].any((1, 2))

    t.update(
        xyz=c[:, :3],
        yaw=c[:, 3],
        turn_angle=yaw,
        dist=speed,
        along=along,
        lateral=abs(side),
        past_dist=np.linalg.norm(old[:, :2] - a[:, :2], axis=1),
        front=center(gain),
        back=center(reverse),
        held=center(fixed),
        wide=center(have),
        support=center(cover & gain),
        shared=center(cover & have),
        reverse=center(wrong & gain),
        flank=gain[:, ~front, 1:].any((1, 2)),
        sideways=sideways,
        moving=walk,
        early_open=center(early),
        late_open=center(late),
        prior=center(prior),
    )

    def stats(v):
        clear = v[:, front, 1:]
        peak = clear.any((1, 2))
        broad = v[:, ~front, 1:].any((1, 2))
        edge = v[:, :, 1:].any(2)
        left = (edge & (ANGLES < 0)).sum(1)
        right = (edge & (ANGLES > 0)).sum(1)
        return np.c_[
            peak,
            clear.mean((1, 2)),
            v[:, front, 0].any(1),
            broad,
            edge.mean(1),
            abs(left - right) / 6,
            peak * sideways,
            peak * (yaw >= 20),
            peak * t["ready"],
            peak * t["steady"],
        ]

    def help_sign(s):
        return np.c_[
            center(s & have),
            center(s & gain),
            (s & gain).mean((1, 2)),
            (s & have).mean((1, 2)),
            (s & gain)[:, ~front].any((1, 2)),
        ]

    pose = np.c_[
        speed / 125,
        along / 125,
        side / 125,
        abs(side) / 125,
        walk,
        sideways,
        (yaw < 5),
        yaw / 90,
        (yaw < 5) * sideways,
        t["past_dist"] / 125,
        c[:, 2] / 500,
    ]
    blocks = dict(
        base=x[:, plans["actual"]],
        pose=pose,
        change=x[:, plans["change"][-7:]],
        have=stats(have),
        gain=stats(gain),
        fixed=stats(fixed),
        reverse=stats(reverse),
        prior=stats(prior),
        late=stats(late),
        early=stats(early),
        cover=help_sign(cover),
        wrong=help_sign(wrong),
        compact=x[:, small["dynamic"]],
    )
    indices = {}
    n = 0
    for k, z in blocks.items():
        indices[k] = np.arange(n, n + z.shape[1])
        n += z.shape[1]

    def cols(*keys):
        return np.concatenate([indices[k] for k in keys])

    common = ("base", "pose", "change", "have")
    models = dict(motion=cols("base", "pose"), lane=cols("base", "pose", "change"), static=cols(*common))
    for k in ["gain", "fixed", "reverse", "prior", "late", "early"]:
        models[k] = cols(*common, k)
    for k in ["cover", "wrong"]:
        models[k] = cols(*common, "gain", k)
    models["trajectory"] = cols(*common, "gain", "early", "late")
    q = np.r_[indices["compact"], indices["pose"][:5], indices["change"][:4], indices["have"][:4]]
    tiny = {"static": q}
    for k in ["gain", "fixed", "reverse", "prior"]:
        tiny[k] = np.r_[q, indices[k][:5]]
    for k in ["cover", "wrong"]:
        tiny[k] = np.r_[tiny["gain"], indices[k]]
    tiny["visible"] = np.r_[indices["compact"], indices["pose"][:5], indices["have"][:3]]
    tiny["recent"] = np.r_[tiny["visible"], indices["late"][:3], indices["late"][6]]
    models["point"] = np.r_[models["motion"], indices["gain"][:3], indices["gain"][6]]
    models["recent"] = np.r_[models["motion"], indices["late"][:3], indices["late"][6]]
    models["old"] = np.r_[models["motion"], indices["early"][:3], indices["early"][6]]
    models["recent_control"] = np.r_[models["lane"], indices["late"][:3], indices["late"][6]]
    for label, k in [("aimed", "fixed"), ("mirrored", "reverse"), ("visible", "have")]:
        models[label] = np.r_[models["motion"], indices[k][:3], indices[k][6]]
    for label, k in [("recent_visible", "late"), ("back_visible", "reverse")]:
        models[label] = np.r_[models["visible"], indices[k][:3], indices[k][6]]
    answers = targets(t, hits)
    np.testing.assert_array_equal(t["late_open"], center(late))
    assert (t["late_open"] <= t["wide"]).all()
    matrix = np.column_stack(list(blocks.values()))
    assert np.isfinite(matrix).all()
    assert (matrix[:, 0] == 1).all()
    return d, t, matrix, models, tiny, answers


def compare(d, t, y, p, rows):
    r = t["r"]
    for name, m in dict(
        all=r >= 0,
        isolated=t["isolated"],
        mobile=t["moving"],
        stable=t["moving"] & ~t["turn"],
        front=t["front"],
        fresh=t["fresh"],
    ).items():
        if m.sum() < 40:
            continue
        ci = bootstrap(d, r[m])
        for task, z in y.items():
            if name != "all" and task not in ("contact", "net"):
                continue
            if task not in ("contact", "net", "late_hit", "late_clean", "net_kill", "clean", "first", "exposed"):
                continue
            for a, b in [
                ("lane", "motion"),
                ("point", "motion"),
                ("point", "aimed"),
                ("point", "mirrored"),
                ("recent_visible", "visible"),
                ("recent_visible", "back_visible"),
                ("recent", "motion"),
                ("recent", "old"),
                ("recent", "point"),
                ("recent_control", "lane"),
                ("static", "lane"),
                ("gain", "motion"),
                ("gain", "lane"),
                ("gain", "static"),
                ("gain", "fixed"),
                ("gain", "reverse"),
                ("gain", "prior"),
                ("late", "early"),
                ("trajectory", "gain"),
                ("cover", "gain"),
                ("cover", "wrong"),
            ]:
                if task not in ("contact", "net") and b not in ("static", "lane", "gain"):
                    continue
                u = p[a][task][m]
                v = p[b][task][m]
                left = (z[m] - u) ** 2
                right = (z[m] - v) ** 2
                rows.append(
                    dict(
                        score="mse",
                        scope=name,
                        model=a,
                        ref=b,
                        task=task,
                        n=m.sum(),
                        rate=z[m].mean(),
                        estimate=u.mean(),
                        loss=left.mean(),
                        baseline=right.mean(),
                        **ci(right - left),
                    )
                )


def group_rates(d, t, y, p, rows):
    r = t["r"]
    f = t["front"]
    cohorts = dict(
        front=f,
        walk=t["held"],
        rear=t["back"],
        earlier=t["prior"],
        wide=t["wide"] & ~f,
        angular=t["flank"] & ~f,
        both=t["flank"] & f,
        steady=f & ~t["turn"],
        turned=f & t["turn"],
        side=f & t["sideways"],
        along=f & t["moving"] & ~t["sideways"],
        isolated=f & t["isolated"],
        early=f & t["early_open"] & ~t["late_open"],
        late=f & t["late_open"],
        protected=f & t["support"],
        unprotected=f & ~t["support"],
        reversed=f & t["reverse"],
        new=f & t["new_lane"],
        other=f & ~t["new_lane"],
        fixed=f & t["held"],
        rotation=f & ~t["held"],
        all=r >= 0,
    )
    for scope, m in cohorts.items():
        if m.sum() < 40:
            continue
        ci = bootstrap(d, r[m])
        for task in ["contact", "net", "clean", "net_kill"]:
            z = y[task][m]
            base = p["static"][task][m]
            rows.append(
                dict(
                    score="observed",
                    scope=scope,
                    task=task,
                    n=m.sum(),
                    rate=z.mean(),
                    estimate=p["gain"][task][m].mean(),
                    other=base.mean(),
                    first=y["first"][m].sum(),
                    incoming=y["exposed"][m].sum(),
                    **ci(z - base),
                )
            )


def train(d, t, x, models, tiny, y, rows):
    r = t["r"]
    p = fit(d, r, x, np.column_stack(list(y.values())), models)
    p = {k: dict(zip(y, z.T, strict=True)) for k, z in p.items()}
    for z in [y, *p.values()]:
        z["net"] = z["first"].astype(float) - z["exposed"]
        z["net_kill"] = z["kill"].astype(float) - z["death"]
    m = y["contact"]
    direction = fit(d, r[m], x[m], y["first"][m, None], tiny)
    ci = bootstrap(d, r[m])
    for a, b in [
        ("gain", "static"),
        ("recent", "visible"),
        ("gain", "fixed"),
        ("gain", "prior"),
        ("gain", "reverse"),
        ("cover", "gain"),
        ("cover", "wrong"),
    ]:
        left = (direction[a][:, 0] - y["first"][m]) ** 2
        right = (direction[b][:, 0] - y["first"][m]) ** 2
        rows.append(
            dict(
                score="conditional",
                scope="all",
                task="direction",
                model=a,
                ref=b,
                n=m.sum(),
                loss=left.mean(),
                baseline=right.mean(),
                **ci(right - left),
            )
        )
    return p


def regularization(d, t, x, models, y, p, rows):
    r = t["r"]
    names = (
        "motion",
        "lane",
        "point",
        "aimed",
        "mirrored",
        "recent",
        "old",
        "recent_control",
        "visible",
        "recent_visible",
        "back_visible",
    )
    forms = {k: models[k] for k in names}
    # Rescale all inputs. Intercept remains unpenalized.
    # A centered signed response avoids subtracting two clipped fits.
    high = fit(d, r, x / 3, np.c_[y["contact"], (1 + y["net"]) / 2, y["first"], y["exposed"]], forms)
    for k, pred in high.items():
        p["shrunk_" + k] = {"contact": pred[:, 0], "net": pred[:, 1] * 2 - 1, "difference": pred[:, 2] - pred[:, 3]}
    for k in ("contact", "net"):
        for a, b in [("point", "motion"), ("recent_visible", "visible")]:
            diff = (p["shrunk_" + b][k] - y[k]) ** 2 - (p["shrunk_" + a][k] - y[k]) ** 2
            arena = d["map"].to_numpy()[r]
            for omit in np.unique(arena):
                mask = arena != omit
                rows.append(
                    dict(score="drop_map", scope=omit, model=a, ref=b, task=k, n=mask.sum(), gain=diff[mask].mean())
                )
    for scope, mask in dict(all=r >= 0, isolated=t["isolated"], moving=t["moving"]).items():
        ci = bootstrap(d, r[mask])
        for a, b in [
            ("point", "motion"),
            ("point", "aimed"),
            ("point", "mirrored"),
            ("recent", "motion"),
            ("recent", "old"),
            ("recent", "point"),
            ("recent_control", "lane"),
            ("recent_visible", "visible"),
            ("recent_visible", "back_visible"),
        ]:
            for key in ("contact", "net", "difference"):
                if scope != "all" and (key == "difference" or a not in ("point", "recent")):
                    continue
                val = y["contact" if key == "contact" else "net"][mask]
                u = p["shrunk_" + a][key][mask]
                v = p["shrunk_" + b][key][mask]
                left = (val - u) ** 2
                right = (val - v) ** 2
                rows.append(
                    dict(
                        score="shrunk",
                        scope=scope,
                        model=a,
                        ref=b,
                        task=key,
                        n=mask.sum(),
                        rate=val.mean(),
                        estimate=u.mean(),
                        loss=left.mean(),
                        baseline=right.mean(),
                        **ci(right - left),
                    )
                )


def matched(d, t, y, p, rows):
    """Match without outcome access. Pair opportunities across rounds."""
    from scipy.spatial.distance import cdist

    r = t["r"]
    xyz = t["xyz"]
    yaw = t["yaw"]
    speed = t["dist"]
    turn = t["turn_angle"]
    clock = d.seconds.to_numpy()[r]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    rounds = d["round"].to_numpy()[r]
    group = 2 * demo + t["i"] // 5
    fields = np.c_[
        xyz / [300, 300, 90],
        np.cos(np.deg2rad(yaw)) * 2,
        np.sin(np.deg2rad(yaw)) * 2,
        speed / 45,
        t["lateral"] / 40,
        t["along"] / 45,
        t["past_dist"] / 60,
        turn / 30,
        clock / 25,
        t["ready"] * 2,
        t["isolated"],
        t["step_past"],
        t["steady"],
    ]
    for name, mask, flag in [
        ("line", t["wide"], t["front"]),
        ("local", t["wide"], t["front"]),
        ("tight", t["wide"], t["front"]),
        ("moving", t["wide"] & t["moving"], t["front"]),
        ("cross", t["wide"] & t["sideways"], t["front"]),
        ("hold", t["wide"] & ~t["turn"], t["front"]),
        ("late", t["wide"], t["late_open"]),
        ("late_tight", t["wide"], t["late_open"]),
        ("late_half", t["wide"] & (rounds <= 24), t["late_open"]),
        ("late_slot", t["wide"] & (rounds <= 24), t["late_open"]),
        ("late_age", t["wide"], t["late_open"]),
        ("late_opening", t["wide"] & t["new_lane"], t["late_open"]),
        ("late_side", t["wide"] & t["sideways"], t["late_open"]),
        ("late_cover", t["late_open"], t["shared"]),
        ("late_isolated", t["wide"] & t["isolated"], t["late_open"]),
        ("early", t["wide"], t["early_open"]),
        ("previous", t["wide"], t["prior"]),
        ("lane", t["wide"], t["new_lane"]),
        ("cover", t["front"], t["support"]),
    ]:
        pairs = []
        for g in np.unique(group[mask]):
            a = np.flatnonzero(mask & flag & (group == g))
            b = np.flatnonzero(mask & ~flag & (group == g))
            if not len(a) * len(b):
                continue
            costs = cdist(fields[a], fields[b])
            tight = name in ("tight", "late_tight")
            allowed = (rounds[a, None] != rounds[b]) & (abs(clock[a, None] - clock[b]) <= (20 if tight else 35))
            allowed &= abs(speed[a, None] - speed[b]) <= (30 if tight else 50)
            allowed &= abs(turn[a, None] - turn[b]) <= 30
            if name != "line":
                allowed &= cdist(xyz[a], xyz[b]) <= (350 if tight else 650)
                allowed &= abs(wrap(yaw[a, None] - yaw[b])) <= (30 if tight else 55)
            if name in ("late_half", "late_slot"):
                allowed &= (rounds[a, None] - 1) // 12 == (rounds[b] - 1) // 12
            if name == "late_slot":
                allowed &= t["i"][a, None] == t["i"][b]
            if name == "late_age":
                allowed &= (abs(t["age"][a, None] - t["age"][b]) <= 1) & (t["step_past"][a, None] == t["step_past"][b])
            if tight:
                allowed &= t["ready"][a, None] == t["ready"][b]
            ai, bi = np.where(allowed)
            used = set()
            for z in np.argsort(costs[ai, bi], kind="stable"):
                left, right = a[ai[z]], b[bi[z]]
                if left in used or right in used:
                    continue
                pairs.append((left, right))
                used.update((left, right))
        if len(pairs) < 20:
            continue
        one, two = np.array(pairs).T
        ci = bootstrap(d, r[one])
        for task, v in dict(
            contact=y["contact"],
            net=y["net"],
            clean=y["clean"],
            speed=speed,
            lateral=t["lateral"],
            turn=turn,
            clock=clock,
        ).items():
            if task not in ("contact", "net", "clean") and name not in ("tight", "local", "late"):
                continue
            a = v[one].astype(float)
            b = v[two].astype(float)
            extra = {}
            if task in p["static"]:
                for model in ("static", "gain"):
                    pred = p[model][task]
                    extra["estimate" if model == "gain" else "expected"] = (pred[one] - pred[two]).mean()
            rows.append(
                dict(
                    score="match",
                    scope=name,
                    task=task,
                    n=len(one),
                    rate=a.mean(),
                    other=b.mean(),
                    position=np.linalg.norm(xyz[one] - xyz[two], axis=1).mean(),
                    yaw_error=abs(wrap(yaw[one] - yaw[two])).mean(),
                    **extra,
                    **ci(a - b),
                )
            )


def alerts(d, t, y, p, rows):
    r = t["r"]
    pid = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] * 10 + t["i"]
    order = np.argsort(d.seconds.to_numpy()[r], kind="stable")
    for label, z in p.items():
        if label not in (
            "gain",
            "motion",
            "point",
            "recent",
            "shrunk_recent",
            "shrunk_motion",
            "shrunk_point",
            "shrunk_recent_visible",
        ):
            continue
        prob = z["contact"]
        for lo, hi in [(0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 1.01)]:
            m = (prob >= lo) & (prob < hi)
            if m.sum() < 20:
                continue
            rows.append(
                dict(
                    score="calibration",
                    scope=lo,
                    model=label,
                    n=m.sum(),
                    estimate=prob[m].mean(),
                    rate=y["contact"][m].mean(),
                    **bootstrap(d, r[m])(y["contact"][m] - prob[m]),
                )
            )
    flags = dict(
        front=t["front"],
        cross=t["front"] & t["sideways"],
        late=t["late_open"],
        mid=t["front"] & t["flank"],
        both=t["late_open"] & t["sideways"],
        fresh=t["late_open"] & t["fresh"],
        early=t["early_open"] & ~t["late_open"],
        wide=t["wide"],
        new=t["new_lane"],
        all=r >= 0,
    )
    for label in (
        "gain",
        "lane",
        "motion",
        "static",
        "recent",
        "point",
        "shrunk_recent",
        "shrunk_motion",
        "shrunk_point",
        "shrunk_recent_visible",
    ):
        prob = p[label]["contact"]
        for threshold in (0.15, 0.25):
            flags[f"{label}_{threshold}"] = prob >= threshold
    for name, mask in flags.items():
        ix = order[mask[order]]
        keep = ix[np.unique(pid[ix], return_index=True)[1]]
        if len(keep) < 20:
            continue
        truth = y["contact"][keep]
        model = name.rsplit("_", 1)[0] if "_0." in name else "gain"
        rows.append(
            dict(
                score="alert",
                scope=name,
                n=len(keep),
                rate=truth.mean(),
                estimate=p[model]["contact"][keep].mean(),
                hits=truth.sum(),
                miss=(~truth).sum(),
                first=y["first"][keep].sum(),
                incoming=y["exposed"][keep].sum(),
                delayed=t["late"][keep].sum(),
                other=p["motion"]["contact"][keep].mean(),
                **bootstrap(d, r[keep])(y["net"][keep]),
            )
        )


def main():
    d, t, x, models, tiny, y = prepare()
    rows = []
    p = train(d, t, x, models, tiny, y, rows)
    compare(d, t, y, p, rows)
    regularization(d, t, x, models, y, p, rows)
    matched(d, t, y, p, rows)
    alerts(d, t, y, p, rows)
    group_rates(d, t, y, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "inletview.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
