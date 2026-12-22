"""Salal. Can the injured player clear cover? Development only.

Primary comparison at tick +16. Forecast death by +144 for surviving
victims with at least one surviving teammate and potential sight of
an opponent from -16 through +16. Test body vs centers. Grouped fits
exclude both teams, tournament and map. No post-pause observations as
predictors. Other results exploratory. Overlapping episodes allowed.
A second +32 cohort is separately fit and scored through +160 ticks.

Base reuses Meranti's extra design, including health, equipment value, sight,
movement, gun and injury history, approximate hearing and ally state.
Potential sight uses map, view, scope, flash and smoke estimates. Source
for static rays is the eye location of the last possible rival contact
nearest the injured player's crosshair in the latest positive frame.
Keep the location frozen even if that enemy has moved. Do not use hidden
source identity or coordinates. Allies are assumed to exchange reports.

Centers probes the injured player's eye and torso height. Central adds
a leg level. Body includes two lateral samples per level, 9 units each
side. Narrow and wide use 6 and 12 instead. Shoulders summarizes the six
higher rays. Wrong rotates the marker and probes 90 degrees, earlier
places the body 16 ticks earlier. History measures changes over 16 ticks,
stale shifts by eight. Space probes 45 units on either side. Forward
extends horizontal movement of the last eight ticks for sixteen more.
Reverse mirrors it. Lag uses the preceding displacement. These rays
approximate static cover without ballistics, path or penetration checks.

Friendly adds possible shared sight, friend aim and unblocked lines to
the marker. Actual requires a single helper with ray access, facing
within 12 degrees, positive clip and no reload or flash. Peer rotates
the latter flags across teammate slots. These are estimates of support,
not awareness, perception or causal benefits.

Targets follow Meranti through 128 ticks after forecast or round end.
Lost means death. Snap covers ticks 1..16, near 17..63 and late 64..128.
Initial means death by the original gun attacker. Trade requires a
teammate killing that attacker by gun strictly later within 128 ticks
of death. Unpaid means Initial without Trade. Hit includes all HP loss.
Same means teammate gun HP on that attacker before the injured player
dies. Survive_return means own gun HP and survival. Hidden requires
a living player with nine blocked rays to the same fixed point at +16
from the forecast. Missing later poses and earlier endings fail this
criterion. Escape adds survival through horizon. Neither requires
the marker still correspond to an enemy. Won is eventual round outcome.

Brier gain favors named model. Ridge predictions clipped to unit interval.
Logistic uses L2 penalty 4 excluding intercept. Branch fits two separate
ridge forecasts of winning given death or survival, training labels only,
then weights by prospective death risk. Shift measures change in forecast
from centers to body. Direct and full are direct centers and body models.
Intervals are series bootstraps conditional on fits and matching.

First in Check picks one earliest eligible case per round. Edge means
both centers blocked with at least one clear body sample. Hidden groups
use current full blockage. First_edge and first_hidden split one earliest
center-blocked case per round. Pair contrasts disjoint rounds matched
within demo, side and current contact status by pre-match centers risk,
health, marker range and age. Full contrasts all rays clear against some
occlusion despite all three central rays clear. Central relaxes that
condition to two central rays. Rate and estimate are left and right means,
gain is their difference. Alert uses earliest call at threshold per round
with highest estimate breaking ties. Other rate, alert and drill gains
are observed minus expected. Lag is median seconds to a classified event,
or to death among deaths in drills. Half and second count delays >=32
and >=64 ticks. Motion and outcomes may reflect shared tactical context.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from cedarview16 import closest, events
from history16 import OUT, development
from merantiview16 import logs, prepare
from refugegrid16 import read
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import AGES, angle, eye, gaze, unit


def norm(x):
    return np.linalg.norm(x, axis=-1)


def sample(d, z, ep, vis, sound, raw, age):
    t, y, x, forms = prepare(d, z, ep, raw, vis, sound, age)
    idx = np.searchsorted(ep, t["e"])
    np.testing.assert_array_equal(ep[idx], t["e"])
    cut = AGES.searchsorted(age)
    views = vis[: cut + 1, idx, t["j"]].transpose(1, 0, 2)
    seen = views.any(-1)
    np.testing.assert_array_equal(t["seen"], seen[:, -1])
    keep = seen.any(1)
    views = views[keep]
    seen = seen[keep]
    t = {k: v[keep] for k, v in t.items()}
    y = {k: v[keep] for k, v in y.items()}
    e, j, r = t["e"], t["j"], t["r"]
    row = np.arange(len(j))
    last = cut - seen[:, ::-1].argmax(1)
    frame = z["off"].searchsorted(AGES[last])
    snap = z["x"][e, frame]
    slot, contact, summary = closest(snap, views[row, last], j)
    assert (slot >= 0).all()
    src = eye(contact)
    t.update(src=src, memory=age - AGES[last], latest=seen[:, -1], first_seen=seen[:, 2], since=seen.sum(1))
    times = z["off"].searchsorted([age - 32, age - 24, age - 16, age - 8, age])
    np.testing.assert_array_equal(z["off"][times], np.arange(age - 32, age + 1, 8))
    pos = z["x"][e[:, None], times]
    assert np.all(pos[row, :, j, 5] > 0)
    # Outcomes only, after selection.
    _, fall, killer, gun = events(d, z)
    source = z["i"][e]
    when = fall[r, j]
    die = when <= t["clock"] + 128
    np.testing.assert_array_equal(die, y["lost"])
    initial = (killer[r, j] == source) & gun[r, j] & die
    enemy = fall[r, source]
    other = killer[r, source]
    paid = (
        gun[r, source] & (other >= 0) & (other // 5 == j // 5) & (other != j) & (enemy > when) & (enemy <= when + 128)
    )
    y.update(
        initial=initial,
        trade=initial & paid,
        unpaid=initial & ~paid,
        survive_return=y["returning"] & ~die,
        clean=(~die) & (~y["hit"]),
        near=die & (t["dead"] > 16) & (t["dead"] < 64),
    )
    t.update(viewers=vis[cut, idx[keep], :, slot], direction=summary, wait=age)
    return t, y, x[keep][:, forms["extra"]], pos


def coverage(d, t, pos):
    r, j, src = t["r"], t["j"], t["src"]
    n = len(r)
    row = np.arange(n)
    team = j[:, None] // 5 * 5 + (j[:, None] + np.arange(5)) % 5
    trace = pos[row, :, j]
    now = trace[:, -1]
    origin = eye(now)
    delta = origin - src
    cross = unit(np.c_[-delta[:, 1], delta[:, 0], np.zeros(n)])
    # Three columns across defender silhouette at three heights.
    # Use same lateral axis for all temporal and orientation controls.
    lateral = cross[:, None, None, :] * np.array([0, 9, -9])[None, None, :, None]

    def body(p):
        pts = eye(p)[:, None, :].repeat(3, axis=1)
        pts[:, :, 2] = p[:, 2, None] + np.array([64, 45, 23]) - p[:, 11, None] * np.array([18, 14, 7])
        return (pts[:, :, None, :] + lateral).reshape(n, 9, 3)

    center = body(now)
    move = now[:, :3] - trace[:, -2, :3]
    before = trace[:, -2, :3] - trace[:, -3, :3]
    move[:, 2] = 0
    before[:, 2] = 0
    ring = cross[:, None, :] * np.array([-45, 45])[None, :, None]
    sweep = np.concatenate([center + ring[:, 0:1], center + ring[:, 1:2]], 1)
    alt = src.copy()
    alt[:, :2] = origin[:, :2] + np.c_[delta[:, 1], -delta[:, 0]]
    # Keep the fake marker's range and recompute its transverse axis.
    wrong = center.copy()
    wrong[:, :, :2] = origin[:, None, :2] + np.stack(
        [-(center[:, :, 1] - origin[:, None, 1]), center[:, :, 0] - origin[:, None, 0]], -1
    )
    allies = pos[row[:, None], -1, team[:, 1:]]
    team_pos = allies.reshape(-1, allies.shape[-1])
    helper = eye(team_pos).reshape(n, 4, 3)
    zones = dict(
        present=center,
        narrow=center - np.tile(lateral[:, 0], (1, 3, 1)) / 3,
        wide=center + np.tile(lateral[:, 0], (1, 3, 1)) / 3,
        old=body(trace[:, -3]),
        prior=body(trace[:, -5]),
        recent=body(trace[:, -2]),
        ring=sweep,
        rotate=wrong,
        forward=center + 2 * move[:, None],
        reverse=center - 2 * move[:, None],
        lag=center + 2 * before[:, None],
        friends=helper,
    )
    flags = {name: np.zeros(v.shape[:2], bool) for name, v in zones.items()}
    for name, index in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for key, v in zones.items():
            marker = alt if key == "rotate" else src
            raw = clear(scene, np.repeat(marker[index], v.shape[1], 0), v[index].reshape(-1, 3))
            flags[key][index] = raw.reshape(len(index), -1)
        del mesh, scene, tri
    return flags, allies, team[:, 1:], helper


def design(d, t, pos, basic):
    flags, allies, ids, helper = coverage(d, t, pos)
    n = len(t["r"])
    row = np.arange(n)
    src = t["src"]
    j = t["j"]
    trace = pos[row, :, j]
    now = trace[:, -1]
    prev = trace[:, -2]
    dist = norm(eye(now) - src)
    target = unit(src - eye(now))
    cross = unit(np.c_[-target[:, 1], target[:, 0], np.zeros(n)])
    err = angle(gaze(now), target)
    t.update(err=err, range=dist)

    def motion(a, b):
        change = a[:, :3] - b[:, :3]
        side = (cross * change).sum(1)
        forward = (target * change).sum(1)
        return np.c_[
            norm(change) / 32,
            abs(side) / 32,
            side / 32,
            forward / 32,
            forward > 6,
            abs(wrap(a[:, 3] - b[:, 3])) / 40,
            a[:, 11],
            a[:, 11] - b[:, 11],
        ]

    context = np.c_[
        t["direction"],
        t["memory"] / 32,
        t["memory"] == 0,
        t["first_seen"],
        t["since"] / 5,
        err / 90,
        err < 5,
        np.exp(-err / 10),
        dist / 1000,
        np.exp(-dist / 600),
        abs(eye(now)[:, 2] - src[:, 2]) / 100,
        motion(now, prev),
        motion(prev, trace[:, -3]),
    ]
    present = flags["present"]
    centers = present[:, [0, 3]]
    t["center"] = centers.all(1)
    t["middle"] = present[:, ::3].all(1)
    t["blocked"] = ~centers.any(1)

    def shape(mask):
        grid = mask.reshape(n, 3, 3)
        return np.c_[
            mask.mean(1),
            mask.any(1),
            mask.all(1),
            grid[:, :, 0].sum(1) / 3,
            grid[:, 0].mean(1),
            grid[:, 1].mean(1),
            grid[:, 2].mean(1),
            grid[:, :, 1].mean(1) - grid[:, :, 2].mean(1),
        ]

    open_now = present.mean(1)
    t.update(
        open=open_now,
        old=flags["old"].mean(1),
        recent=flags["recent"].mean(1),
        forward=flags["forward"].mean(1),
        reverse=flags["reverse"].mean(1),
    )

    def pair(h, g):
        former = h.mean(1)
        current = g.mean(1)
        return np.c_[
            current - former,
            (current < 0.25) & (former >= 0.75),
            (current >= 0.75) & (former < 0.25),
            np.abs(current - former),
            (h & ~g).mean(1),
            (g & ~h).mean(1),
        ]

    ring = flags["ring"].reshape(n, 2, 9).mean(2)

    def shift(v):
        a = flags[v]
        return np.c_[pair(present, a), a.mean(1), a.any(1)]

    live = allies[:, :, 5] > 0
    ready = live & (allies[:, :, 8] > 0) & (allies[:, :, 9] == 0) & (allies[:, :, 14] <= 0)
    heading = gaze(allies.reshape(-1, allies.shape[-1])).reshape(n, 4, 3)
    alignment = (heading * unit(src[:, None] - helper)).sum(-1)
    near = alignment > np.cos(np.deg2rad(12))
    wall = flags["friends"] & live
    visible = t["viewers"][row[:, None], ids] & live
    t["aid"] = (wall & ready & near).any(1)

    def cover(angle_ready):
        good = angle_ready & wall
        return np.c_[
            good.any(1), good.sum(1), (good & visible).sum(1), good.any(1) * (1 - open_now), good.any(1) * open_now
        ]

    def visibility(v):
        return np.c_[v.any(1), v.all(1), v.mean(1)]

    blocks = dict(
        narrow=shape(flags["narrow"]),
        wide=shape(flags["wide"]),
        central=np.c_[present[:, 6], visibility(present[:, ::3])],
        shoulders=visibility(present[:, :6]),
        legs=visibility(present[:, 6:]),
        context=context,
        centers=centers,
        body=shape(present),
        wrong=shape(flags["rotate"]),
        earlier=shape(flags["old"]),
        history=np.c_[pair(flags["old"], flags["recent"]), pair(flags["recent"], present)],
        stale=np.c_[pair(flags["prior"], flags["old"]), pair(flags["old"], flags["recent"])],
        space=np.c_[ring, ring.min(1), ring.max(1), ring.max(1) - ring.min(1)],
        forward=shift("forward"),
        reverse=shift("reverse"),
        lag=shift("lag"),
        friendly=np.c_[
            visible.sum(1),
            wall.sum(1),
            (near & live).sum(1),
            (near & ready).sum(1),
            (wall & ready).sum(1),
            (near & visible).sum(1),
        ],
        aim=np.c_[(near & live).sum(1), (near & ready).sum(1)],
        wall=np.c_[wall.sum(1), (wall & ready).sum(1)],
        view=np.c_[visible.sum(1), (visible & ready).sum(1)],
        actual=cover(near & ready),
        peer=cover(np.roll(near & ready, 1, axis=1)),
    )
    cols = {}
    begin = basic.shape[1]
    for key, v in blocks.items():
        cols[key] = np.arange(begin, begin + v.shape[1])
        begin += v.shape[1]
    cols["base"] = np.arange(basic.shape[1])
    models = {"base": cols["base"]}

    def add(name, prior):
        models[name] = np.r_[models[prior], cols[name]]

    add("context", "base")
    add("centers", "context")
    for key in ("body", "wrong", "earlier", "narrow", "wide", "central", "shoulders", "legs"):
        add(key, "centers")
    for key in ("history", "stale", "space"):
        add(key, "body")
    for key in ("forward", "reverse", "lag", "friendly"):
        add(key, "space")
    for key in ("actual", "peer"):
        add(key, "friendly")
    for key in ("aim", "wall", "view"):
        add(key, "space")
    x = np.c_[basic, np.column_stack(list(blocks.values())).astype(float) / 2]
    assert np.isfinite(x).all()
    return x, models


def scores(d, t, y, p, out):
    r = t["r"]
    ci = bootstrap(d, r)
    for task in [
        "lost",
        "hit",
        "initial",
        "won",
        "same",
        "snap",
        "near",
        "late",
        "survive_return",
        "unpaid",
        "trade",
        "recover",
        "hidden",
        "escape",
    ]:
        err = {key: (v[task] - y[task]) ** 2 for key, v in p.items()}
        for key, ref in [
            ("body", "centers"),
            ("centers", "context"),
            ("context", "base"),
            ("body", "wrong"),
            ("body", "earlier"),
            ("history", "body"),
            ("history", "stale"),
            ("space", "body"),
            ("forward", "space"),
            ("forward", "reverse"),
            ("forward", "lag"),
            ("friendly", "space"),
            ("actual", "friendly"),
            ("actual", "peer"),
            ("body", "central"),
            ("body", "shoulders"),
            ("body", "legs"),
            ("body", "narrow"),
            ("body", "wide"),
            ("friendly", "aim"),
            ("friendly", "wall"),
            ("friendly", "view"),
        ]:
            if task not in ("lost", "same", "hidden", "escape") and (key, ref) not in [
                ("body", "centers"),
                ("body", "central"),
                ("history", "body"),
                ("forward", "space"),
                ("friendly", "space"),
                ("friendly", "view"),
                ("actual", "friendly"),
            ]:
                continue
            out.append(
                dict(
                    test="fit",
                    age=t["wait"],
                    task=task,
                    name=key,
                    ref=ref,
                    n=len(r),
                    events=y[task].sum(),
                    brier=err[key].mean(),
                    base=err[ref].mean(),
                    **ci(err[ref] - err[key]),
                )
            )


def audit(d, t, y, p, out):
    age = t["wait"]
    r = t["r"]
    order = np.lexsort((t["j"], t["clock"]))
    first = order[np.unique(r[order], return_index=True)[1]]
    seen = t["seen"]
    full = t["open"] == 1
    mixed = (t["open"] > 0) & ~full
    groups = dict(
        first=np.isin(np.arange(len(r)), first),
        ten=t["exact"],
        ongoing=t["full"],
        seen=seen,
        gone=~seen,
        moving=abs(t["open"] - t["old"]) > 0.1,
        open=t["center"],
        concrete=t["middle"],
        step=t["ownstep"],
        gun=t["owngun"],
        pressure=t["injury"],
        no_fire=t["noshot"],
        earlier=t["first_seen"],
        armed=t["aid"],
    )
    for scope, mask in groups.items():
        if mask.sum() < 40:
            continue
        ci = bootstrap(d, r[mask])
        for task, name, ref in [
            ("lost", "body", "centers"),
            ("lost", "body", "central"),
            ("lost", "body", "earlier"),
            ("lost", "forward", "space"),
            ("won", "body", "centers"),
            ("same", "friendly", "space"),
        ]:
            actual = y[task][mask]
            a = (actual - p[name][task][mask]) ** 2
            b = (actual - p[ref][task][mask]) ** 2
            out.append(
                dict(
                    test="check",
                    age=age,
                    scope=scope,
                    task=task,
                    name=name,
                    ref=ref,
                    n=len(a),
                    events=actual.sum(),
                    brier=a.mean(),
                    base=b.mean(),
                    **ci(b - a),
                )
            )
    for scope, mask in dict(
        full=full,
        partial=mixed,
        clear=t["open"] == 0,
        shoulder=t["middle"] & mixed,
        lower=t["center"] & ~t["middle"],
        edge=t["blocked"] & mixed,
        closing=(t["old"] >= 0.75) & (t["open"] <= 0.25),
        opening=(t["old"] <= 0.25) & (t["open"] >= 0.75),
        now_open=full & t["latest"],
        now_partial=mixed & t["center"] & t["latest"],
        friend=t["aid"],
        alone=~t["aid"],
        out=~t["latest"] & t["first_seen"],
    ).items():
        if mask.sum() < 20:
            continue
        s = mask
        ci = bootstrap(d, r[s])
        for task, name in [("lost", "centers"), ("same", "space"), ("won", "centers")]:
            a = y[task][s]
            b = p[name][task][s]
            out.append(
                dict(
                    test="rate",
                    age=age,
                    scope=scope,
                    task=task,
                    name=name,
                    n=len(a),
                    events=a.sum(),
                    rate=a.mean(),
                    estimate=b.mean(),
                    lag=np.median(t["dead"][s & y["lost"]]) / 64,
                    **ci(a - b),
                )
            )
    for task, cutoffs, models in [
        ("lost", [0.5, 0.7], ["centers", "body"]),
        ("same", [0.15, 0.30], ["space", "friendly"]),
    ]:
        for cut in cutoffs:
            for name in models:
                v = p[name][task]
                # One alert per round across both squads. Tick, risk, slot tie-break.
                ids = np.flatnonzero(v >= cut)
                o = ids[np.lexsort((t["j"][ids], -v[ids], t["clock"][ids]))]
                k = o[np.unique(r[o], return_index=True)[1]]
                if len(k) < 20:
                    continue
                good = k[y[task][k]]
                delay = t["dead" if task == "lost" else "answer"][good]
                out.append(
                    dict(
                        test="alert",
                        age=age,
                        task=task,
                        name=name,
                        n=len(k),
                        events=len(good),
                        rate=len(good) / len(k),
                        estimate=v[k].mean(),
                        cut=cut,
                        lag=np.median(delay) / 64,
                        early=(delay <= 16).sum(),
                        half=(delay >= 32).sum(),
                        second=(delay >= 64).sum(),
                        won=y["won"][k].mean(),
                        false=len(k) - len(good),
                        rounds=len(first),
                        **bootstrap(d, r[k])(y[task][k] - v[k]),
                    )
                )
                if age == 16 and name == "body" and cut == 0.7:
                    for trial in (good[delay >= 32], k[~y[task][k]]):
                        if len(trial):
                            z = trial[np.argmax((v - p["centers"][task])[trial])]
                            print(
                                "case",
                                t["e"][z],
                                r[z],
                                t["j"][z],
                                v[z],
                                p["centers"][task][z],
                                t["clock"][z],
                                t["dead"][z],
                                t["open"][z],
                                t["old"][z],
                                t["memory"][z],
                                y["won"][z],
                            )


def branch(d, t, y, p, x, forms, out):
    from cedarviewlink16 import conditional
    from exactbridge16 import partners
    from scipy.optimize import minimize
    from scipy.special import expit

    r = t["r"]
    age = t["wait"]
    ci = bootstrap(d, r)
    won = y["won"].astype(float)
    lost = y["lost"].astype(float)
    for mask, name in [(y["lost"], "fail"), (~y["lost"], "safe")]:
        t[name] = conditional(d, r, x, forms, won[:, None], mask, ["centers"])["centers"][:, 0]
    pred = {m: p[m]["lost"] for m in ("centers", "body")}
    # Apply an L2 penalty to
    # everything but the first, constant column. No fold-specific tuning.
    if age == 16:
        for key in ["centers", "body"]:
            z = x[:, forms[key]]
            a = np.zeros(len(r))
            for tr, te in partners(d, r, 0, "both", True):
                train = z[tr]
                goal = lost[tr]

                def cost(w, train=train, goal=goal):
                    eta = train @ w
                    nll = (np.logaddexp(0, eta) - goal * eta).sum() + 2 * (w[1:] @ w[1:])
                    grad = train.T @ (expit(eta) - goal)
                    grad[1:] += 4 * w[1:]
                    return nll, grad

                res = minimize(cost, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=500))
                assert res.success
                a[te] = expit(z[te] @ res.x)
            pred["log_" + key] = a
        for name, ref in [("log_body", "log_centers"), ("log_body", "body")]:
            a = (pred[name] - lost) ** 2
            b = (pred[ref] - lost) ** 2
            out.append(
                dict(
                    test="logistic",
                    age=age,
                    name=name,
                    ref=ref,
                    task="lost",
                    n=len(a),
                    events=lost.sum(),
                    brier=a.mean(),
                    base=b.mean(),
                    **ci(b - a),
                )
            )
    gap = t["safe"] - t["fail"]
    mixed = {name: t["safe"] - gap * q for name, q in pred.items()}
    mixed["direct"] = p["centers"]["won"]
    mixed["full"] = p["body"]["won"]
    for key, ref in [
        ("body", "centers"),
        ("body", "direct"),
        ("body", "full"),
        ("log_body", "log_centers"),
        ("log_body", "direct"),
    ]:
        if key not in mixed:
            continue
        a = (mixed[key] - won) ** 2
        b = (mixed[ref] - won) ** 2
        out.append(
            dict(
                test="branch",
                age=age,
                name=key,
                ref=ref,
                task="won",
                n=len(a),
                events=won.sum(),
                brier=a.mean(),
                base=b.mean(),
                **ci(b - a),
            )
        )
    for key, mask in [
        ("all", r >= 0),
        ("blocked", t["blocked"]),
        ("edge", t["blocked"] & (t["open"] > 0)),
        ("full", t["open"] == 1),
        ("shoulder", t["middle"] & (t["open"] < 1)),
    ]:
        delta = mixed["body"][mask] - mixed["centers"][mask]
        out.append(
            dict(
                test="shift",
                age=age,
                scope=key,
                name="body",
                ref="centers",
                task="won",
                n=len(delta),
                events=won[mask].sum(),
                rate=won[mask].mean(),
                estimate=mixed["body"][mask].mean(),
                **bootstrap(d, r[mask])(delta),
            )
        )


def paired(d, t, y, p, out):
    # Pair disjoint rounds inside a series: all outcomes therefore come
    # from one cluster per pair. No training data include the matched map.
    r = t["r"]
    age = t["wait"]
    meta = d.iloc[r]
    group = meta.groupby(["series", "demo"]).ngroup().to_numpy()
    pred = p["centers"]["lost"]
    health = t["hp"]
    for scope, a, b in [
        ("edge", t["blocked"] & (t["open"] > 0), t["open"] == 0),
        ("full", t["open"] == 1, t["middle"] & (t["open"] < 1)),
        ("central", t["center"] & (t["open"] == 1), t["center"] & (t["open"] < 1)),
    ]:
        pairs = []
        for k in np.unique(group):
            left = np.flatnonzero(a & (group == k))
            right = np.flatnonzero(b & (group == k))
            one = left[:, None]
            ok = (r[one] != r[right]) & (t["side"][one] == t["side"][right]) & (t["seen"][one] == t["seen"][right])
            cost = abs(pred[one] - pred[right]) / 0.12 + abs(health[one] - health[right]) / 45
            cost += abs(t["memory"][one] - t["memory"][right]) / 24
            cost += abs(t["range"][one] - t["range"][right]) / 1800
            i, j = np.where(ok & (cost < 2.5))
            used = set()
            for v in np.argsort(cost[i, j], kind="stable"):
                ix, iy = left[i[v]], right[j[v]]
                if r[ix] not in used and r[iy] not in used:
                    pairs.append((ix, iy))
                    used.update([r[ix], r[iy]])
        if len(pairs) < 20:
            continue
        u, v = np.array(pairs).T
        ci = bootstrap(d, r[u])
        for task, label in dict(
            lost=y["lost"], pred=pred, residual=y["lost"] - pred, hit=y["hit"], unpaid=y["unpaid"], won=y["won"]
        ).items():
            out.append(
                dict(
                    test="pair",
                    scope=scope,
                    task=task,
                    age=age,
                    n=len(u),
                    rate=label[u].mean(),
                    estimate=label[v].mean(),
                    **ci(label[u].astype(float) - label[v]),
                )
            )


def nextscreen(d, z, t, y):
    # Retrospective label only. No filtering on survival or future views.
    r = t["r"]
    src = t["src"]
    pos = z["x"][t["e"], z["off"].searchsorted(t["wait"] + 16), t["j"]]
    live = (pos[:, 5] > 0) & (z["remaining"][t["e"]] >= t["wait"] + 16)
    delta = eye(pos) - src
    cross = unit(np.c_[-delta[:, 1], delta[:, 0], np.zeros(len(r))])
    body = eye(pos)[:, None, :].repeat(3, axis=1)
    body[:, :, 2] = pos[:, 2, None] + np.array([64, 45, 23]) - pos[:, 11, None] * np.array([18, 14, 7])
    points = (body[:, :, None, :] + cross[:, None, None, :] * np.array([0, 9, -9])[None, None, :, None]).reshape(
        len(r), 9, 3
    )
    hidden = np.zeros(len(r), bool)
    for name, ix in d.iloc[r].groupby("map").indices.items():
        ids = ix[live[ix]]
        if not len(ids):
            continue
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        flags = clear(scene, np.repeat(src[ids], 9, 0), points[ids].reshape(-1, 3))
        hidden[ids] = ~flags.reshape(len(ids), 9).any(1)
        del mesh, scene, tri
    y.update(hidden=hidden, escape=hidden & ~y["lost"])


def drill(d, t, y, p, out):
    r = t["r"]
    edge = t["blocked"] & (t["open"] > 0)
    hidden = t["open"] == 0
    approach = (t["forward"] == 0) & (t["reverse"] > 0)
    back = (t["forward"] > 0) & (t["reverse"] == 0)
    first = np.zeros(len(r), bool)
    valid = np.flatnonzero(t["blocked"])
    o = valid[np.lexsort((t["j"][valid], t["clock"][valid]))]
    first[o[np.unique(r[o], return_index=True)[1]]] = True
    groups = dict(
        edge=edge,
        hidden=hidden,
        first_edge=edge & first,
        first_hidden=hidden & first,
        trailing_edge=edge & ~t["seen"] & t["first_seen"],
        trailing_hidden=hidden & ~t["seen"] & t["first_seen"],
        moving_in=edge & approach,
        moving_out=edge & back,
        projected=edge & (t["forward"] == 0),
        projected_open=edge & (t["forward"] > 0),
        keep=hidden & (t["forward"] == 0),
        peek=hidden & (t["forward"] > 0),
        dodge=(t["open"] > 0) & approach,
        expose=(t["open"] > 0) & back,
    )
    for key, m in groups.items():
        if m.sum() < 15:
            continue
        q = bootstrap(d, r[m])
        wait = t["dead"][m & y["lost"]]
        for task, name in [("lost", "body"), ("hidden", "forward"), ("escape", "forward")]:
            a = y[task][m]
            b = p[name][task][m]
            out.append(
                dict(
                    test="drill",
                    age=t["wait"],
                    scope=key,
                    task=task,
                    name=name,
                    n=m.sum(),
                    events=a.sum(),
                    rate=a.mean(),
                    estimate=b.mean(),
                    lag=np.median(wait) / 64 if len(wait) else np.nan,
                    half=(wait >= 32).sum(),
                    second=(wait >= 64).sum(),
                    won=y["won"][m].mean(),
                    **q(a - b),
                )
            )
        if key == "first_edge" and t["wait"] == 16:
            for result in [y["lost"] & (t["dead"] >= 64), ~y["lost"]]:
                ids = np.flatnonzero(m & result & ~t["seen"] & t["first_seen"])
                if len(ids):
                    v = ids[np.argmax(p["body"]["lost"][ids] - p["centers"]["lost"][ids])]
                    print(
                        "edge",
                        t["e"][v],
                        r[v],
                        t["j"][v],
                        t["clock"][v],
                        p["body"]["lost"][v],
                        p["centers"]["lost"][v],
                        t["dead"][v],
                        t["open"][v],
                        t["old"][v],
                        t["forward"][v],
                        t["memory"][v],
                        y["hidden"][v],
                        y["won"][v],
                    )
    for key, m in [("edge", edge), ("hidden", hidden), ("affected", approach | back)]:
        ci = bootstrap(d, r[m])
        for task in ["hidden", "escape", "lost"]:
            for ref in ["space", "reverse", "lag"]:
                a = (p["forward"][task][m] - y[task][m]) ** 2
                b = (p[ref][task][m] - y[task][m]) ** 2
                out.append(
                    dict(
                        test="movement",
                        scope=key,
                        age=t["wait"],
                        task=task,
                        name="forward",
                        ref=ref,
                        n=len(a),
                        events=y[task][m].sum(),
                        brier=a.mean(),
                        base=b.mean(),
                        **ci(b - a),
                    )
                )


def run():
    d = development()[0]
    z = read()
    with np.load(OUT / "zephyrview-rays-local.npz") as f:
        ep, vis = f["ep"], f["visible"]
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        np.testing.assert_array_equal(f["ep"], ep)
        sound = f["sound"]
    log = logs(z, ep)
    out = []
    for age in [16, 32]:
        t, y, basic, pos = sample(d, z, ep, vis, sound, log, age)
        x, forms = design(d, t, pos, basic)
        nextscreen(d, z, t, y)
        pr = fit(d, t["r"], x, np.column_stack(list(y.values())), forms)
        p = {key: {label: v[:, k] for k, label in enumerate(y)} for key, v in pr.items()}
        scores(d, t, y, p, out)
        audit(d, t, y, p, out)
        branch(d, t, y, p, x, forms, out)
        paired(d, t, y, p, out)
        drill(d, t, y, p, out)
    pd.DataFrame(out).to_csv(OUT / "salalview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
