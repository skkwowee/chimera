"""Yarrowbay. Anonymous step reports and subsequent behavior in development.

Fixed primary over Xylia silent and sight-negative 5v5 team-clocks with
at least one step report in the last second. Player Brier on firearm
discharge through tick +64. Compare Route to Direct. All inputs assume
friendly telemetry. Anonymous step messages in estimated radius are
discounted when potentially friendly footsteps occupy the same 125 ms
bin. No inference that reports were perceived, shared or acted on.
No actual rival position or identity enters any forecast. All risk sets
are defined at the pause. Step activity is required for the side only.
Shared requires multiple potential listeners in the latest occupied bin.
Fresh requires no report during the preceding second. Missing streams
count as silence. Sampled screens over the last second account for walls,
scope, smokes and flashes. No claim of a causal response is possible.

Base includes team history and step totals, anonymous gun cues, equipment
and 8 Hz motion. Direct adds individual and paired step patterns. Route
adds Xylia's weighted nav cells from latest report and nonreport geometry,
shortest paths and line changes with half-second extrapolation. Probes
are hypothetical and ignore smoke. Static removes extrapolation, Reverse
reverses it. Wrong cycles report bits, Other cycles the derived features.
Lag uses the bin exactly one second earlier and its friendly positions.
Flat uses equal map cell weights. Timing adds interactions with own motion.
Peer changes the report sequence, Prior uses older motion, Stale uses older
pulses. Log models use logistic regression instead of clipped ridge.

Bayview outcomes include turns of at least 30 degrees at +32 ticks (Fast
at +16), braking from at least 70 to under 30 horizontal units over
successive half seconds and firing through +64. Non-runners count as
negative for Brake. Pivot and Join require a teammate as well. Later is
first personal fire +33..64, Early_fire +1..32. Got is incoming opposing
gun HP by +64, Early is own fire by +64 before taking gun HP. Surprise
is the reverse. Fired_safe requires firing by +64 and neither incoming
gun HP nor death by +128. All endpoints truncate at round end. Screen
is a geometric rival line in a 90 degree horizontal cone at +64, Line
requires a newly aligned pair compared with the same test at the pause.
This separate outcome ignores smoke, pitch, crouch, flash and scope.

Left and Right require surviving to +64 with yaw change of 30 to 150
degrees in the respective direction. Aim adds signed bearing estimates
to Kin's inertia and ally heading controls. Turn_contrast reports fractions
turning toward and away where absolute mean sine exceeds .3.

Pick names one teammate at each qualifying team-clock, First and Call use
one earliest qualifying clock per side-round. Ties go to lower slot. Call
gain is observed minus predicted, Lead is median seconds to fire on hits.
Pair selects two ready reporters by similar speed, yaw change and Direct
fire score. Matched caps differences at 25 units, 15 degrees and .02.
Value and Base are rates for the higher and lower predicted uplift.
Pair gain subtracts the predicted Direct difference. Other gains denote
Brier reduction, higher accuracy or a difference of rates. Training
excludes both teams, tournament and map. Intervals bootstrap series,
holding forecasts fixed. All secondary analyses are exploratory.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from history16 import OUT
from pairpaths16 import graph
from quinceview16 import heading
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from xyliaview16 import direct, norm, route_features, sample


def prepare():
    d, t, _, pooled = sample()
    m = t["signal"]
    t = {k: v[m] for k, v in t.items()}
    r = t["r"]
    team = t["team"]
    pose = t["pos"]
    base, shared = direct(t, pooled[m])
    ready = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r[:, None], :, team]
    recent = ready[:, :, -1]
    change = ready[:, :, -2, :] != recent
    bullets = recent[:, :, 1].clip(0, 30)
    velocity = np.diff(pose[:, :, :, :2], axis=2)
    speed = norm(velocity)
    yaw = wrap(np.diff(pose[:, :, :, 3], axis=2))
    moving = norm(pose[:, :, 16, :2] - pose[:, :, 12, :2])
    carry = heading(pose[:, :, 16, 3])
    last = (velocity[:, :, -1] * carry).sum(-1)
    aux = np.stack(
        [
            recent[:, :, 0] == 4,
            recent[:, :, 0] == 5,
            recent[:, :, 0] == 2,
            (recent[:, :, 2] > 0),
            bullets / 30,
            bullets <= 0,
            change[:, :, 0],
            speed[:, :, -1] / 30,
            speed[:, :, -2] / 30,
            speed[:, :, -1] < 5,
            abs(yaw[:, :, -1]) / 30,
            abs(yaw[:, :, -2]) / 30,
            abs(yaw[:, :, -1]) > 10,
            last / 30,
            (norm(velocity[:, :, -1] - velocity[:, :, -2])) / 30,
            (speed[:, :, -1] - speed[:, :, -4]) / 30,
        ],
        2,
    )
    t.update(
        fast=moving >= 70,
        stable=(abs(wrap(pose[:, :, 16, 3] - pose[:, :, 12, 3])) <= 10) & t["armed"],
        fresh=~t["pulse"][:, :, 8:].any((1, 2)),
    )
    return d, t, dict(base=np.concatenate([base, aux], 2), shared=shared)


def targets(t, d):
    r = t["r"]
    team = t["team"]
    with np.load(OUT / "bayview-local.npz") as f:
        lookup = np.full((len(d), 10), -1)
        lookup[f["r"], f["i"]] = np.arange(len(f["r"]))
        ix = lookup[r[:, None], team]
        assert (ix >= 0).all()
        y = {k: f[k][ix] for k in ["turn", "brake", "fast_turn", "fire", "join", "pivot", "death", "early_fire"]}
    lag = t["own_fire"]
    damage = np.load(OUT / "delayreply-local.npy", mmap_mode="r")[r[:, None], team, 0]
    hurt = np.where(damage > 0, damage, 999)
    np.testing.assert_array_equal(lag <= 64, y["fire"])
    y.update(
        got=(hurt <= 64),
        later=(lag > 32) & (lag <= 64),
        early=(lag <= 64) & (lag < hurt),
        surprise=(hurt <= 64) & (hurt < lag),
        fired_safe=(lag <= 64) & (hurt > 128) & ~y["death"],
    )
    t.update(hurt=hurt)
    return y


def acquired(scene, positions, team):
    # Label construction only. Compare static walls and a 90 degree yaw cone
    # at current and future time for each actual pair. No flash or smoke.
    a = positions[np.arange(len(team))[:, None], team]
    b = positions[np.arange(len(team))[:, None], (team + 5) % 10]
    src = a[:, :, :3].copy()
    dst = b[:, :, :3].copy()
    src[:, :, 2] += 62
    dst[:, :, 2] += 48
    start, end = np.broadcast_arrays(src[:, :, None], dst[:, None])
    view = clear(scene, start.reshape(-1, 3), end.reshape(-1, 3)).reshape(start.shape[:3])
    angle = (heading(a[:, :, 3])[:, :, None] * (end - start)[:, :, :, :2]).sum(-1)
    aligned = angle > 0.707 * norm((end - start)[:, :, :, :2])
    return view & aligned & (a[:, :, None, 4] > 0) & (b[:, None, :, 4] > 0)


def timeline(d, t):
    # Use +64 only. No repaired +32 positions required.
    bank = np.zeros((len(d), 10, 5), np.float32)
    ready = np.zeros(len(d), bool)
    for s, m in d.groupby(["series", "demo"]).indices:
        with np.load(OUT / "bayview_local" / f"{s}_{m}.npz") as f:
            bank[f["r"]] = f["x"][:, 2]
            ready[f["r"]] = True
    r = t["r"]
    assert ready[r].all()
    return bank[r]


def orientation(points, weight, now):
    # Average signed displacement from reticle to the hypothesized region,
    # independent of the actual sign of any future turn.
    head = heading(now[:, :, 3])
    delta = points[None, None, :, :2] - now[:, :, None, :2]
    radius = norm(delta)
    radius = np.maximum(radius, 10)
    cos = (delta * head[:, :, None]).sum(3) / radius
    sin = (delta[:, :, :, 1] * head[:, :, 0, None] - delta[:, :, :, 0] * head[:, :, 1, None]) / radius

    def mean(x):
        return (weight[:, None] * x).sum(2)

    return np.stack(
        [
            mean(sin),
            mean(sin * np.exp(-radius / 700)),
            mean(sin * (cos > 0.35)),
            mean(cos),
            mean(cos > 0.9),
            mean(radius < 500),
        ],
        2,
    )


def posture(t):
    pose = t["pos"]
    body = pose[:, :, 16]
    yaw = body[:, :, 3]
    v = heading(yaw)
    pos = body[:, :, :2]
    gap = pos[:, None] - pos[:, :, None]
    d = norm(gap).clip(1)
    orient = (v[:, :, 0, None] * gap[:, :, :, 1] - v[:, :, 1, None] * gap[:, :, :, 0]) / d
    friendly = np.exp(-d / 500)
    br = []
    for period in (1, 2, 4, 8):
        delta = body[:, :, :2] - pose[:, :, 16 - period, :2]
        shift = wrap(yaw - pose[:, :, 16 - period, 3])
        br.extend(
            [
                np.sin(np.deg2rad(shift)),
                np.sign(shift) * (abs(shift) > 10),
                (delta[:, :, 1] * v[:, :, 0] - delta[:, :, 0] * v[:, :, 1]) / period / 32,
            ]
        )
    br.extend([(friendly * orient).sum(2), (friendly * orient * t["reporters"][:, None]).sum(2)])
    return np.stack(br, 2)


def logit(d, t, x, forms, y, p):
    from exactbridge16 import partners
    from sklearn.linear_model import LogisticRegression

    r = t["r"]
    # Pooled unconditional scoring, including failures when no player fires.
    for key in ["route", "direct", "wrong"]:
        a = x[:, forms[key]]
        val = np.zeros(len(x))
        label = y["fire"].ravel()
        for tr, te in partners(d, r, 0, "both", True):
            fit = LogisticRegression(C=0.10, max_iter=200, tol=0.0002)
            fit.fit(a[tr.repeat(5)], label[tr.repeat(5)])
            val[te.repeat(5)] = fit.predict_proba(a[te.repeat(5)])[:, 1]
        p["log_" + key] = dict(fire=val.reshape(len(r), 5))


def earliest(t, mask, score):
    idx = np.flatnonzero(mask)
    order = np.lexsort((-score[idx], t["r"][idx]))
    choose = idx[order]
    return choose[np.unique(t["seq"][choose], return_index=True)[1]]


def bearing(d, t, y, p, out):
    # Left or right is computed at a fixed time and includes deaths and
    # all non-turns as negatives. Direction features are from the pause.
    r = t["r"]
    signed = y["left"].astype(float) - y["right"]

    def losses(key, ix):
        left = p[key]["left"][ix]
        right = p[key]["right"][ix]
        predicted = left > right
        correct = np.where(predicted, y["left"][ix], y["right"][ix])
        brier = (left - y["left"][ix]) ** 2 + (right - y["right"][ix]) ** 2
        return brier, correct.astype(float)

    for tag, mask in dict(
        all=np.ones_like(signed, bool),
        reporter=t["reporters"],
        other=~t["reporters"],
        fresh=t["reporters"] & t["fresh"][:, None],
        steady=t["reporters"] & t["stable"],
        co=t["reporters"] & t["multi"][:, None],
    ).items():
        ix = np.where(mask)
        ci = bootstrap(d, r[ix[0]])
        for key in ["kin", "aim_wrong", "aim_lag", "aim_flat"]:
            for metric, a, b in zip(("turn_score", "turn_pick"), losses("aim", ix), losses(key, ix), strict=True):
                out.append(
                    dict(
                        test=metric,
                        scope=tag,
                        model="aim",
                        ref=key,
                        task="side",
                        n=len(a),
                        events=np.count_nonzero(signed[ix]),
                        value=a.mean(),
                        base=b.mean(),
                        **ci(b - a if metric == "turn_score" else a - b),
                    )
                )
        for key in ["direction", "peerangle", "oldangle"]:
            m = mask & (abs(t[key]) > 0.3)
            yaw = np.sign(t[key][m]) * signed[m]
            if len(yaw) < 20:
                continue
            out.append(
                dict(
                    test="turn_contrast",
                    scope=tag,
                    model=key,
                    task="side",
                    n=len(yaw),
                    events=np.count_nonzero(yaw),
                    value=(yaw > 0).mean(),
                    base=(yaw < 0).mean(),
                    **bootstrap(d, r[np.where(m)[0]])(yaw),
                )
            )


def alerts(d, t, y, p, out):
    r = t["r"]
    n = len(r)
    for key, ref in [
        ("route", "direct"),
        ("route", "wrong"),
        ("log_route", "log_direct"),
        ("log_route", "route"),
        ("log_route", "log_wrong"),
    ]:
        for task in ["fire", "turn", "line", "brake", "later", "got"]:
            if task not in p[key]:
                continue
            v = p[key][task]
            a = v.argmax(1)
            b = p[ref][task].argmax(1)
            for tag, ix in dict(
                all=np.arange(n),
                first=earliest(t, r >= 0, np.zeros(n)),
                shared=earliest(t, t["multi"], np.zeros(n)),
                fresh=earliest(t, t["fresh"], np.zeros(n)),
            ).items():
                if task != "fire" and (tag != "first" or ref != "direct"):
                    continue
                left = y[task][ix, a[ix]]
                right = y[task][ix, b[ix]]
                out.append(
                    dict(
                        test="pick",
                        scope=tag,
                        task=task,
                        model=key,
                        ref=ref,
                        n=len(ix),
                        events=left.sum(),
                        possible=y[task][ix].any(1).sum(),
                        value=left.mean(),
                        base=right.mean(),
                        predicted=v[ix, a[ix]].mean(),
                        **bootstrap(d, r[ix])(left.astype(float) - right),
                    )
                )
    for key in ("route", "direct", "log_route", "log_direct"):
        for task, levels in dict(
            fire=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30], turn=[0.3, 0.4, 0.5], line=[0.08, 0.12]
        ).items():
            if task not in p[key]:
                continue
            score = p[key][task].max(1)
            name = p[key][task].argmax(1)
            for level in levels:
                idx = earliest(t, score >= level, score)
                if len(idx) < 15:
                    continue
                j = name[idx]
                result = y[task][idx, j]
                lead = t["own_fire"][idx, j]
                out.append(
                    dict(
                        test="call",
                        task=task,
                        model=key,
                        n=len(idx),
                        cut=level,
                        events=result.sum(),
                        value=result.mean(),
                        predicted=score[idx].mean(),
                        rounds=len(np.unique(t["seq"])),
                        false=(~result).sum(),
                        any=y[task][idx].any(1).sum(),
                        shots=(lead <= 64).sum(),
                        before=((lead < t["hurt"][idx, j]) & (lead <= 64)).sum(),
                        safe=y["fired_safe"][idx, j].sum(),
                        injury=y["got"][idx, j].sum(),
                        lead=np.median(lead[result]) / 64 if task == "fire" and result.any() else np.nan,
                        late=((lead > 32) & (lead <= 64)).sum(),
                        new=y["line"][idx, j].sum(),
                        **bootstrap(d, r[idx])(result - score[idx]),
                    )
                )
                if task == "fire" and key == "log_route" and level == 0.10:
                    for tag, select in [
                        ("success", result & (lead > 32)),
                        ("miss", ~result & ~y[task][idx].any(1)),
                        ("other", ~result & y[task][idx].any(1)),
                    ]:
                        rows = idx[select]
                        if not len(rows):
                            continue
                        i = rows[score[rows].argmax()]
                        slot = name[i]
                        print(
                            tag,
                            "r",
                            r[i],
                            "side",
                            t["side"][i],
                            "share",
                            t["team"][i, t["reporters"][i]],
                            "choice",
                            t["team"][i, slot],
                            "forecast",
                            score[i],
                            "fire",
                            t["own_fire"][i],
                            "hurt",
                            t["hurt"][i, slot],
                            "new",
                            y["line"][i, slot],
                            "yaw",
                            t["yaw"][i, slot],
                            "won",
                            t["won"][i],
                        )


def pairs(d, t, y, p, out):
    # Within a single step bin. Select one pair of reporting teammates
    # by baseline similarity only, break ties by slot order.
    r = t["r"]
    i, j = np.triu_indices(5, 1)
    a = t["reporters"] & t["armed"]
    eligible = a[:, i] & a[:, j]
    v = t["motion"][:, :, 0] * 125
    delta = abs(v[:, i] - v[:, j])
    yaw = t["motion"][:, :, 5] * 60
    turn = abs(yaw[:, i] - yaw[:, j])
    risk = p["direct"]["fire"]
    diff = abs(risk[:, i] - risk[:, j])
    cost = diff / 0.02 + delta / 50 + turn / 45
    choice = np.where(eligible, cost, np.inf).argmin(1)
    left, right = i[choice], j[choice]
    u = np.arange(len(r))
    valid = eligible.any(1)
    tight = valid & (delta[u, choice] <= 25) & (turn[u, choice] <= 15) & (diff[u, choice] <= 0.02)
    for scope, subset in dict(all=valid, matched=tight, first=earliest(t, valid, np.zeros(len(r)))).items():
        ix = np.flatnonzero(subset) if subset.dtype == bool else subset
        ci = bootstrap(d, r[ix])
        for model in ["route", "wrong", "lag", "log_route"]:
            baseline = "log_direct" if model == "log_route" else "direct"
            gain = p[model]["fire"] - p[baseline]["fire"]
            higher = gain[u, left] >= gain[u, right]
            up = np.where(higher, left, right)[ix]
            down = np.where(higher, right, left)[ix]
            for task in ["fire", "turn", "line", "later", "got"]:
                if model != "route" and task != "fire":
                    continue
                event = y[task]
                yes = event[ix, up].astype(float)
                no = event[ix, down].astype(float)
                prob = p["direct"][task]
                forecast = prob[ix, up] - prob[ix, down]
                out.append(
                    dict(
                        test="pair",
                        scope=scope,
                        model=model,
                        task=task,
                        n=len(ix),
                        events=yes.sum(),
                        value=yes.mean(),
                        base=no.mean(),
                        predicted=forecast.mean(),
                        **ci(yes - no - forecast),
                    )
                )


def hypothesis(points, pose, age, report):
    from scipy.spatial.distance import cdist
    from scipy.special import expit

    ix = np.arange(len(age))
    origin = (pose[ix, :, 16 - age, :3] + pose[ix, :, 15 - age, :3]) / 2
    dist = cdist(origin.reshape(-1, 3), points).reshape(len(pose), 5, -1)
    p = 0.04 + 0.92 * expit((1100 - dist) / 80)
    odds = np.where(report[:, :, None], p, 1 - p).prod(1)
    return odds / odds.sum(1, keepdims=True)


def routes(d, t, blocks, y):
    from scipy.sparse.csgraph import dijkstra

    r = t["r"]
    n = len(r)
    future = timeline(d, t)
    current = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r, -1][:, :, [0, 1, 2, 3, 5]]
    new = np.zeros((n, 5), bool)
    gain = new.copy()
    for name, m in d.iloc[r].groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        shortest, prev = dijkstra(adj, directed=False, return_predecessors=True)
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        was = acquired(scene, current[m], t["team"][m])
        now = acquired(scene, future[m], t["team"][m])
        new[m] = (now & ~was).any(2)
        gain[m] = now.any(2)
        keep = np.unique(np.floor(tree.data / [128, 128, 96]), axis=0, return_index=True)[1]
        points = tree.data[keep]
        for start in range(0, len(m), 160):
            ix = m[start : start + 160]
            pose = t["pos"][ix]
            bits = t["pulse"][ix]
            age = t["age"][ix]
            rr = np.arange(len(ix))
            report = t["reporters"][ix]
            w = hypothesis(points, pose, age, report)
            wrong = hypothesis(points, pose, age, np.roll(report, 1, axis=1))
            old = hypothesis(points, pose, age + 8, bits[rr, :, age + 8])
            flat = np.full_like(w, 1 / len(points))
            for key, weight in [("route", w), ("wrong", wrong), ("lag", old), ("flat", flat)]:
                parts = route_features(scene, points, weight, pose[:, :, 16], pose[:, :, 12], tree, shortest, prev)
                tag = "aim" if key == "route" else "aim_" + key
                if tag not in blocks:
                    blocks[tag] = np.zeros((n, 5, 6))
                blocks[tag][ix] = orientation(points, weight, pose[:, :, 16])
                for label, value in zip([key, key + "_plus", key + "_minus"], parts, strict=True):
                    if label not in blocks:
                        blocks[label] = np.zeros((n, 5, value.shape[2]))
                    blocks[label][ix] = value
        del mesh, scene, tri
    y.update(line=new, screen=gain, openfire=new & y["fire"])
    end = future[np.arange(n)[:, None], t["team"]]
    turn = wrap(end[:, :, 3] - t["now"][:, :, 3])
    t["yaw"] = turn
    t["direction"] = blocks["aim"][:, :, 0]
    t["oldangle"] = blocks["aim_lag"][:, :, 0]
    t["peerangle"] = blocks["aim_wrong"][:, :, 0]
    y.update(
        left=(turn >= 30) & (turn <= 150) & (end[:, :, 4] > 0),
        right=(turn <= -30) & (turn >= -150) & (end[:, :, 4] > 0),
    )


def variants(t, blocks):
    now = t["pulse"][:, :, :8]
    previous = t["pulse"][:, :, 8:]
    state = t["motion"]
    earlier = t["previous"]

    def detail(report, motion):
        onset = report.any(2)
        age = report.argmax(2)
        shared = (report.sum(1) > 1)[:, None] & report
        unique = report & ~shared
        flags = np.stack(
            [
                onset,
                age / 8,
                onset & (age < 2),
                onset & (age >= 4),
                unique.any(2),
                shared.any(2),
                report.sum(2) > 2,
                report[:, :, :4].any(2) & ~report[:, :, 4:].any(2),
            ],
            2,
        )
        return np.concatenate(
            [flags, motion * onset[:, :, None], motion[:, :, [0, 2, 5, 7, 8]] * shared.any(2)[:, :, None]], 2
        )

    blocks.update(
        timing=detail(now, state),
        prior=detail(now, earlier),
        peer=detail(np.roll(now, 1, axis=1), state),
        stale=detail(previous, state),
    )
    blocks["permuted"] = np.roll(blocks["route"], 1, axis=1)
    blocks["altplus"] = np.roll(blocks["route_plus"], 1, axis=1)
    blocks["posture"] = posture(t)
    cols = {}
    offset = 0
    for name, v in blocks.items():
        cols[name] = np.arange(offset, offset + v.shape[2])
        offset += v.shape[2]
    base = cols["base"]
    direct = np.r_[base, cols["shared"]]
    full = np.r_[direct, cols["route"], cols["route_plus"]]
    forms = dict(
        base=base,
        direct=direct,
        route=full,
        static=np.r_[direct, cols["route"]],
        reverse=np.r_[direct, cols["route"], cols["route_minus"]],
        other=np.r_[direct, cols["permuted"], cols["altplus"]],
    )
    for name in ["wrong", "lag", "flat"]:
        forms[name] = np.r_[direct, cols[name], cols[name + "_plus"]]
    for name in ["timing", "prior", "peer", "stale"]:
        forms[name] = np.r_[full, cols[name]]
    forms["kin"] = np.r_[full, cols["posture"]]
    for key in ["aim", "aim_wrong", "aim_lag", "aim_flat"]:
        forms[key] = np.r_[forms["kin"], cols[key]]
    return np.concatenate(list(blocks.values()), 2).reshape(-1, offset) / 2, forms


def forecast(d, t, x, forms, y):
    r = t["r"]
    labs = np.stack(list(y.values()), 2)
    pred = fit(d, r.repeat(5), x, labs.reshape(-1, len(y)), forms)
    return {k: dict(zip(y, v.reshape(labs.shape).transpose(2, 0, 1), strict=True)) for k, v in pred.items()}


def scores(d, t, y, p):
    out = []
    r = t["r"]
    for scope, mask in dict(
        all=r >= 0, shared=t["multi"], fresh=t["fresh"], t=t["side"] == 0, ct=t["side"] == 1
    ).items():
        ci = bootstrap(d, r[mask])
        for task, truth in y.items():
            if scope != "all" and task not in ["fire", "line", "turn"]:
                continue
            loss = {k: ((v[task][mask] - truth[mask]) ** 2).mean(1) for k, v in p.items() if task in v}
            for name, ref in [
                ("route", "direct"),
                ("direct", "base"),
                ("route", "wrong"),
                ("route", "lag"),
                ("route", "flat"),
                ("route", "other"),
                ("route", "static"),
                ("route", "reverse"),
                ("timing", "route"),
                ("timing", "prior"),
                ("timing", "peer"),
                ("timing", "stale"),
                ("log_route", "log_direct"),
                ("log_route", "route"),
                ("log_route", "log_wrong"),
            ]:
                if name not in loss or ref not in loss:
                    continue
                if (scope != "all" or task not in ["fire", "line", "turn", "brake"]) and ref not in [
                    "direct",
                    "wrong",
                    "base",
                ]:
                    continue
                out.append(
                    dict(
                        test="brier",
                        scope=scope,
                        task=task,
                        model=name,
                        ref=ref,
                        n=truth[mask].size,
                        events=truth[mask].sum(),
                        value=loss[name].mean(),
                        base=loss[ref].mean(),
                        rate=truth[mask].mean(),
                        predicted=p[name][task][mask].mean(),
                        **ci(loss[ref] - loss[name]),
                    )
                )
    return out


def run():
    d, t, b = prepare()
    y = targets(t, d)
    routes(d, t, b, y)
    x, forms = variants(t, b)
    print("fit", x.shape, flush=True)
    p = forecast(d, t, x, forms, y)
    logit(d, t, x, forms, y, p)
    out = scores(d, t, y, p)
    bearing(d, t, y, p, out)
    alerts(d, t, y, p, out)
    pairs(d, t, y, p, out)
    pd.DataFrame(out).to_csv(OUT / "yarrowbayview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
