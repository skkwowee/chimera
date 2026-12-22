"""Ilmenite. Separating engagement risk, timing and participant.

Primary development contrast: time-dependent role softmax versus shared
role (same design and event probabilities) for clean team contact. Score
one 11-way summed Brier vector: none or one of five friendly players,
1..3 or >3..5 seconds. No failure or short round is dropped. Use
Hematite starts (5v5, preplant, no team discharge since round start,
no estimated screen at 3 samples in the past second). Clean means no
gun discharge, gun HP or death anywhere before +64 ticks. The first
opposing firearm HP by +320 must have a unique pair. Other outcomes
including earlier contacts are coded none. Neither start nor evaluation
requires future survival, contact, visibility or a real cue response.

Assume players can share friendly telemetry and anonymous step and
gun reports. No opposing equipment, position, identity or action outside
estimated cues enters an input. Octants are estimates, not perception.

Hematite estimates opportunity for hearing from anonymous 125 ms bins.
Step cues use replay radius, 8 Hz listener interpolation and remove
bins with other friendly steps in range. A coarse bearing is relative
to the listener's last pre-bin yaw. Missing reports count as silence.
Gun flags use nominal 1100 or 2000 unit distance thresholds.
Prior screens account for approximate map, FOV, smoke and flash.

Fit wait probability, contact conditional on wait, and near conditional
on contact by penalized logistic models. The nominally shared softmax
estimates five conditional roles given contact. Timed also weights some
inputs by interval (+.6 vs -.6) during fitting. It scores both schedules,
multiplying by the predicted time masses, never the held outcome. Gate
uses Hematite's team hazard with Shared roles, Reference uses Hematite's
gated team risk and Track roles, Direct changes its team risk to the
Hematite direct model. Reference and Direct receive the same estimated
near fraction as Shared. Ridge and softmax predictions come from
the corresponding training fold, no stacking of held predictions.
Tests exclude event, teams and map (strict), event and teams (teams),
or map only (maps). No reserved games used.

Body uses individual movement, spacing, gear, exposure and estimated
gun activity. Timing adds step occupancy and anonymous onset controls.
Face adds alignment over two seconds. Shared further includes motion
after a listener's latest step preceded by 375 ms silence and teammates'
coverage of their nominal bearing marker. Peer cycles reports, Old uses
earlier movement, Mirror reflects relative angles. These are association
tests, not causes of decisions or safety advice.

Exploratory Nav: at the latest occupied bin in two seconds, locate
hypothetical navigation cells by range and angular agreement of
reporting teammates. A single hypothesized region can be wrong when
different sounds coincide. Predict roles from Face and 32 deterministic
weighted-quantile probes of distance, facing, static access and openings
at 0.75s linear continuation. No dynamic smoke on hypothetical rays.
Back reverses movement, Blind removes angle votes, Plain reverses
angles. Static drops motion, Range keeps the proximity channel alone.
Nav_gate swaps in the Reference event risk. Nav_pooled tries pooled
probes on the estimated risk and timing as well.

Joint, Name, Time and Team add the residual no-contact probability;
Near/Far put all alternatives outside that period in the final class.
Hits count correct top non-null labels. Conditional rows score role
given a realized exchange for diagnosis. First rows select chronological
first qualifying alert per side-round. Gain there is precision minus
mean forecast, lead and impact median seconds to activity and HP among
hits. Fixed rows compare picks at identical clocks, gain accuracy
difference. Prior10 and Nav10 use the reference or Nav_gate top score >=.10 for that task.
Steps requires a report within one second, Team requires
20% predicted risk, Both requires both. Other gains are reductions in
summed Brier. Intervals resample series holding predictions fixed.
Secondary analyses include multiple comparisons. Printed slots one-based,
missing slot zero and 999 denotes absent events. Ticks are 64 per second.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from exactbridge16 import partners
from hematiteview16 import cues, features, prepare
from history16 import OUT
from quinceview16 import heading
from rotateroute16 import bootstrap
from scipy.special import softmax
from varisciteview16 import logistic, ridge


def response(t, condition):
    # Choose the latest occupied bin preceded by three empty bins
    # within the last 1.5 seconds. Orient a nominal 700-unit marker
    # from the listener's position and yaw immediately before the bin.
    pulse = t["quadrant"]
    if condition == "peer":
        pulse = np.roll(pulse, 1, axis=1)
    if condition == "mirror":
        pulse = pulse[:, :, :, -np.arange(8)]
    activity = pulse.any(3)
    onset = activity[:, :, :12] & ~activity[:, :, 1:13] & ~activity[:, :, 2:14] & ~activity[:, :, 3:15]
    age = onset.argmax(2)
    valid = onset.any(2)
    n = len(age)
    idx = np.arange(n)[:, None], np.arange(5)
    flags = pulse[*idx, age]
    # Each occupied sector has unit weight. Retain only unambiguous vectors.
    local = flags @ heading(np.arange(8) * 45) / flags.sum(2).clip(1)[:, :, None]
    valid &= np.linalg.norm(local, axis=2) > 0.5
    pose = t["pos"]
    earlier = pose[*idx, 15 - age]
    left = np.stack([-np.sin(np.deg2rad(earlier[:, :, 3])), np.cos(np.deg2rad(earlier[:, :, 3]))], axis=2)
    facing = heading(earlier[:, :, 3])
    marker = earlier[:, :, :2] + 700 * (facing * local[:, :, :1] + left * local[:, :, 1:])

    # Actor k with respect to the marker reported by listener i.
    def relative(state):
        offset = marker[:, :, None, :] - state[:, :, :, :2]
        distance = np.linalg.norm(offset, axis=3)
        alignment = (heading(state[:, :, :, 3]) * offset).sum(3) / distance.clip(1)
        return distance, alignment

    start = pose[np.arange(n)[:, None, None], np.arange(5)[None, None, :], 15 - age[:, :, None]]
    end = pose[:, None, :, 16]
    if condition == "placebo":
        end = start
        start = pose[np.arange(n)[:, None, None], np.arange(5)[None, None, :], 11 - age[:, :, None]]
    a, orig = relative(start)
    b, now = relative(end)
    weights = np.exp(-a / 700) * valid[:, :, None]
    self_mask = np.eye(5, dtype=bool)[None]
    toward = (a - b) / 150
    turn = now - orig
    other = weights * ~self_mask
    overlap = (b < 700) & (now > 0.65)
    shared = overlap & ~self_mask
    current = np.stack(
        [
            valid,
            valid * age / 12,
            valid * activity[:, :, :4].any(2),
            valid * onset.sum(2) / 2,
            valid * np.sum(flags, 2) / 2,
            other.sum(1),
            other.max(1),
            other.sum(2),
        ],
        2,
    )
    own = (
        np.stack(
            [
                orig[*idx, np.arange(5)],
                turn[*idx, np.arange(5)],
                toward[*idx, np.arange(5)],
                now[*idx, np.arange(5)],
                overlap[*idx, np.arange(5)],
                shared.sum(2) / 4,
                (shared * other).sum(2),
            ],
            2,
        )
        * valid[:, :, None]
    )
    help = np.stack(
        [
            (other * now).sum(1),
            (other * turn).sum(1),
            (other * toward).sum(1),
            (other * overlap).sum(1),
            (other * overlap * turn).sum(1),
        ],
        2,
    )
    if condition == "real":
        t["onset"] = valid
        t["shift"] = ((turn > 0.25) & overlap & ~self_mask & valid[:, :, None]).any(1)
    return current, np.concatenate([own, help], axis=2)


def footprints(d, t):
    # Exploratory static-map probes. At the latest common occupied
    # bin, candidate nav cells receive votes from all listeners.
    # No observed opposing positions enter this operation.
    from pathlib import Path

    from pairpaths16 import graph
    from sight16 import TriangleMesh, clear, rtcore_scene

    n = len(t["r"])
    report = t["quadrant"]
    age = report.any((1, 3)).argmax(1)
    valid = report.any((1, 2, 3))
    pose = t["pos"]
    bins = report[np.arange(n), :, age]
    flags = bins.any(2)
    pre = pose[np.arange(n), :, 15 - age]
    here = pose[:, :, 16]
    local = bins @ heading(np.arange(8) * 45) / bins.sum(2).clip(1)[:, :, None]
    yaw = heading(pre[:, :, 3])
    axis = yaw * local[:, :, :1] + np.stack([-yaw[:, :, 1], yaw[:, :, 0]], 2) * local[:, :, 1:]
    v = here[:, :, :3] - pose[:, :, 12, :3]
    v[:, :, 2] = 0
    v *= np.minimum(1, 125 / np.linalg.norm(v, axis=2).clip(1))[:, :, None]
    features = {k: np.zeros((n, 5, 12)) for k in ("nav", "back", "blind", "plain")}
    for name, indices in d.iloc[t["r"]].groupby("map").indices.items():
        tree, _ = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        grid = tree.data
        grid = grid[np.unique(np.floor(grid / [128, 128, 96]), axis=0, return_index=True)[1]]
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        active = indices[valid[indices]]
        for h in range(0, len(active), 64):
            ix = active[h : h + 64]
            diff = grid[None, None] - pre[ix, :, None, :3]
            dist = np.linalg.norm(diff, axis=3)
            alignment = (diff[:, :, :, :2] * axis[ix, :, None]).sum(3) / dist.clip(1)
            weight = flags[ix, :, None]
            align = (alignment * weight).sum(1) / weight.sum(1).clip(1)
            range_cost = ((dist / 950) ** 4 * weight).sum(1) / weight.sum(1).clip(1)
            eyes = here[ix, :, :3].copy()
            eyes[:, :, 2] += 60
            head = heading(here[ix, :, 3])

            def probe(q, scale, ix=ix, eyes=eyes, grid=grid, scene=scene, head=head):
                target = grid[np.stack([np.searchsorted(np.cumsum(row), (np.arange(32) + 0.5) / 32) for row in q])]
                chest = target[:, None] + [0, 0, 48]
                shift = eyes + scale * v[ix]
                ok = clear(scene, eyes.reshape(-1, 3), shift.reshape(-1, 3)).reshape(len(ix), 5)
                shift[~ok] = eyes[~ok]

                def line(pos):
                    left, right = np.broadcast_arrays(pos[:, :, None], chest)
                    return clear(scene, left.reshape(-1, 3), right.reshape(-1, 3)).reshape(left.shape[:-1])

                now = line(eyes)
                after = line(shift)
                delta = chest - eyes[:, :, None]
                near = np.linalg.norm(delta, axis=3)
                angle = (head[:, :, None] * delta[:, :, :, :2]).sum(3) / near.clip(1)
                forward = (near - np.linalg.norm(chest - shift[:, :, None], axis=3)) / 175
                exposed = after & ~now
                other = (after.sum(1, keepdims=True) - after) > 0
                return np.stack(
                    [
                        np.exp(-near / 700),
                        angle,
                        now,
                        after,
                        forward,
                        exposed,
                        exposed & (angle > 0.5),
                        exposed & ~other,
                        after & (angle > 0.7),
                        after & other,
                        (near < 700) & (angle > 0.5),
                        forward * angle,
                    ],
                    axis=3,
                ).mean(2)

            vote = softmax(7 * align - range_cost, axis=1)
            features["nav"][ix] = probe(vote, 1.5)
            features["back"][ix] = probe(vote, -1.5)
            features["blind"][ix] = probe(softmax(-range_cost, axis=1), 1.5)
            features["plain"][ix] = probe(softmax(-7 * align - range_cost, axis=1), 1.5)
        del mesh, scene, tri
    return features


def inputs(d, t, team):
    n = len(t["r"])
    inputs = t["actor_inputs"]
    body = inputs["body"]
    x = body[
        :, :, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 21, 22, 23, 25, 28, 30, 34, 35, 36, 38, 39, 40]
    ]
    gun = body[:, :, -6:]
    state = np.concatenate([x, gun], 2)
    base = inputs["track_base"]
    # Capture persistence over four successive 0.5s periods.
    bits = t["heard"].reshape(n, 5, 4, 4)
    busy = bits.any(3)
    current = t["heard"][:, :, :8]
    frontal = inputs["track"][:, :, -14:]
    occupancy = np.concatenate([busy, bits.mean(3), base[:, :, -7:], base[:, :, 63:70]], 2)
    ctx, action = response(t, "real")
    context = np.concatenate([state, occupancy, ctx], axis=2)
    face = np.concatenate([context, frontal], axis=2)
    designs = dict(
        body=state,
        timing=context,
        face=face,
        shared=np.concatenate([face, action], axis=2),
        peer=np.concatenate([face, response(t, "peer")[1]], axis=2),
        old=np.concatenate([face, response(t, "placebo")[1]], axis=2),
        mirror=np.concatenate([face, response(t, "mirror")[1]], axis=2),
    )
    probes = footprints(d, t)
    for tag, block in probes.items():
        designs[tag] = np.concatenate([face, block], axis=2)
    designs["static"] = np.concatenate([face, probes["nav"][:, :, :3]], axis=2)
    designs["range"] = np.concatenate([face, probes["nav"][:, :, :1]], axis=2)
    role = {name: v.astype(float) - v.mean(1, keepdims=True) for name, v in designs.items()}

    def pool(z):
        return np.c_[z.mean(1), z.max(1)]

    pub = team["current"][:, :7]
    group = np.c_[
        pub,
        pool(state[:, :, [0, 2, 3, 5, 6, 9, 13, 16, 22, 23]]),
        t["bits"].any((1, 2)),
        t["bits"].sum((1, 2)) / 10,
        busy.sum(1) / 5,
        current.any(1).sum(1) / 8,
        t["reported"],
        t["busy"] * t["reported"],
        t["side"] * t["reported"],
        pub[:, 1] * t["reported"],
        pool(ctx[:, :, :4]),
    ]
    assert np.isfinite(group).all()
    spatial = np.c_[group, pool(probes["nav"][:, :, :4]), pool(probes["nav"][:, :, 5:8])]
    return role, group, spatial


def choose(x, target, l2=28):
    # Penalized conditional logistic likelihood. Each observation
    # has five alternatives and exactly one winning slot.
    m = x.shape[2]
    flat = x.reshape(-1, m)
    observed = x[target].sum(0)
    w = np.zeros(m)
    reg = np.eye(m) * l2
    for _ in range(5):
        p = softmax(x @ w, axis=1)
        weighted = x * p[:, :, None]
        avg = weighted.sum(1)
        gradient = avg.sum(0) - observed + reg @ w
        h = flat.T @ weighted.reshape(-1, m) - avg.T @ avg + reg
        w -= np.linalg.solve(h, gradient)
    return w


def reference(t, y, team, b, folds):
    # Reproduce previous clipped-ridge gate plus normalized centered
    # actor shares. Also return the direct team contact forecast.
    n = len(b)
    x = team["current"]
    event = y["contact"]
    good = ~y["early"]
    rate = ridge(x, np.c_[y["early"], event].astype(float), np.ones(n, bool), b, folds, 75, True)
    active = ridge(x, event[:, None].astype(float), good, b, folds, 75, True)
    player = t["actor_inputs"]["track"]
    a = player - player.mean(1, keepdims=True)
    label = t["actor"][:, None] == t["team"]
    shares = ridge(a.reshape(n * 5, -1), (label - 0.2).reshape(-1, 1), event.repeat(5), b.repeat(5), folds, 65, False)
    out = {}
    for s in folds:
        wait, direct = rate[s].clip(0.001, 0.999).T
        total = (1 - wait) * active[s][:, 0].clip(0.001, 0.999)
        p = (shares[s].reshape(n, 5) + 0.2).clip(0.01, 0.99)
        out[s] = (direct, total, p / p.sum(1, keepdims=True))
    return out


def predict(d, t, y, team, full=True):
    role, group, spatial = inputs(d, t, team)
    r = t["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, b = np.unique(demo, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[ix]]
    folds = dict(strict=list(partners(d, r[ix], 0, "both", True)))
    if full:
        folds.update(
            teams=list(partners(d, r[ix], 0, "both", False)), maps=[(arena != m, arena == m) for m in np.unique(arena)]
        )
    prev = reference(t, y, team, b, folds)
    actual = t["team"] == t["actor"][:, None]
    ok = ~y["early"]
    event = y["contact"]
    soon = t["lag"] <= 192
    assert (actual[event].sum(1) == 1).all()
    # Shrink time interactions more strongly than shared effects.
    x = role["shared"]
    mod = x[:, :, [2, 3, 5, 6, 9, 13, 16, 22, 23, 35, 36, 37, 38, -1, -3, -4, -9, -10, -11]]

    def timed(a, sgn):
        return np.concatenate([x[a], mod[a] * (sgn * 0.6)], axis=2)

    result = {}
    n = len(r)
    for split, plans in folds.items():
        direct, reference_mass, prior = prev[split]
        names = (
            list(role)
            if split == "strict"
            else ["shared", "timing", "face", "nav", "back", "blind", "plain", "static", "range"]
        )
        values = {
            k: np.zeros((n, 2, 5))
            for k in names + ["timed", "gate", "reference", "direct", "flat", "nav_gate", "nav_pooled"]
        }
        q = np.zeros(n)
        for fit, test in plans:
            tr, te = fit[b], test[b]
            assert not (tr & te).any()
            selected = tr & event
            wait = logistic(group, tr, ok, te)
            active = logistic(group, tr & ok, event, te)
            early = logistic(group, selected, soon, te)
            q[te] = wait * active
            map_mass = logistic(spatial, tr, ok, te) * logistic(spatial, tr & ok, event, te)
            map_time = logistic(spatial, selected, soon, te)
            schedule = np.c_[early, 1 - early][:, :, None]
            base = schedule * q[te, None, None]
            values["flat"][te] = base / 5
            values["reference"][te] = schedule * reference_mass[te, None, None] * prior[te, None]
            values["direct"][te] = schedule * direct[te, None, None] * prior[te, None]
            for name in names:
                w = choose(role[name][selected], actual[selected])
                share = softmax(role[name][te] @ w, axis=1)
                values[name][te] = base * share[:, None, :]
                if name == "nav":
                    values["nav_gate"][te] = schedule * reference_mass[te, None, None] * share[:, None, :]
                    values["nav_pooled"][te] = (
                        np.c_[map_time, 1 - map_time][:, :, None] * map_mass[:, None, None] * share[:, None, :]
                    )
                if name == "shared":
                    values["gate"][te] = schedule * reference_mass[te, None, None] * share[:, None, :]
            # The observed interval enters only in fitting. Generate
            # both hypothetical choices before seeing any test outcome.
            design = timed(selected, np.where(soon[selected], 1.0, -1.0)[:, None, None])
            beta = choose(design, actual[selected])
            for k, sign in enumerate([1.0, -1.0]):
                values["timed"][te, k, :] = base[:, k] * softmax(timed(te, sign) @ beta, axis=1)
        for name, value in values.items():
            assert np.isfinite(value).all() and (value >= 0).all()
            if name not in ("reference", "gate", "direct", "nav_gate", "nav_pooled"):
                np.testing.assert_allclose(value.sum((1, 2)), q)
        result[split] = values
        print(split, len(plans), "expected", q.sum(), flush=True)
    return result


def targets(t, y):
    actor = (t["team"] == t["actor"][:, None]) & y["contact"][:, None]
    near = t["lag"] <= 192
    return np.stack([actor & near[:, None], actor & ~near[:, None]], 1)


def matrix(arr, key):
    if key == "joint":
        return arr.reshape(len(arr), 10)
    if key == "name":
        return arr.sum(1)
    if key == "time":
        return arr.sum(2)
    if key == "team":
        return arr.sum((1, 2))[:, None]
    if key == "near":
        return arr[:, 0]
    if key == "far":
        return arr[:, 1]
    raise KeyError(key)


def errors(pred, truth):
    # Add explicit no-event class to scored mass.
    delta = pred - truth
    return (delta * delta).sum(1) + delta.sum(1) ** 2


def score(d, t, y, p, rows):
    truth = targets(t, y)
    n = len(truth)
    event = y["contact"]
    recent = t["reported"]
    onset = t["onset"].any(1)
    people = t["heard_now"].sum(1)
    scopes = dict(
        all=np.ones(n, bool),
        step=recent,
        older=~recent & t["heard"][:, :, 8:].any((1, 2)),
        fresh=recent & ~t["heard"][:, :, 8:].any((1, 2)),
        repeat=recent & t["heard"][:, :, 8:].any((1, 2)),
        gun=t["busy"],
        onset=onset,
        shift=t["shift"].any(1),
        several=people >= 2,
        CT=t["side"] == 1,
        T=t["side"] == 0,
    )
    comparisons = [
        ("timed", "shared"),
        ("timed", "reference"),
        ("shared", "reference"),
        ("shared", "gate"),
        ("gate", "reference"),
        ("timed", "direct"),
        ("shared", "face"),
        ("shared", "timing"),
        ("shared", "body"),
        ("face", "timing"),
        ("shared", "peer"),
        ("shared", "old"),
        ("shared", "mirror"),
    ]
    comparisons.extend([("nav", "face"), ("nav", "back"), ("nav", "blind"), ("nav", "plain")])
    comparisons.extend(
        [
            ("nav", "static"),
            ("nav", "range"),
            ("static", "range"),
            ("range", "face"),
            ("nav_gate", "reference"),
            ("nav", "reference"),
            ("nav_pooled", "nav"),
        ]
    )
    for scope, mask in scopes.items():
        rows.append(
            dict(
                task="coverage",
                scope=scope,
                n=mask.sum(),
                hits=event[mask].sum(),
                soon=truth[mask, 0].sum(),
                early=y["early"][mask].sum(),
                solo=y["solo"][mask].sum(),
                helped=y["live_answer"][mask].sum(),
                won=y["win"][mask].sum(),
            )
        )
        ci = bootstrap(d, t["r"][mask])
        for split, pred in p.items():
            if scope != "all" and split != "strict":
                continue
            for task in ("joint", "name", "time", "team", "near", "far"):
                if scope != "all" and task not in ("joint", "name"):
                    continue
                outcome = matrix(truth[mask], task)
                probs = {k: matrix(q[mask], task) for k, q in pred.items()}
                loss = {k: errors(v, outcome) for k, v in probs.items()}
                for model, ref in comparisons:
                    if ref not in pred:
                        continue
                    if scope not in ("all", "step") and (model, ref) not in (
                        ("timed", "shared"),
                        ("timed", "reference"),
                        ("nav", "face"),
                        ("nav", "range"),
                        ("nav_gate", "reference"),
                        ("shared", "face"),
                    ):
                        continue
                    if task in ("time", "team") and (model, ref) not in (
                        ("timed", "reference"),
                        ("timed", "direct"),
                        ("nav_pooled", "nav"),
                    ):
                        continue
                    if split != "strict" and task not in ("joint", "name", "team"):
                        continue
                    hit = outcome[np.arange(len(outcome)), probs[model].argmax(1)]
                    old = outcome[np.arange(len(outcome)), probs[ref].argmax(1)]
                    rows.append(
                        dict(
                            task=task,
                            scope=scope,
                            split=split,
                            model=model,
                            ref=ref,
                            n=mask.sum(),
                            events=outcome.sum(),
                            hits=hit.sum(),
                            base_hits=old.sum(),
                            estimate=probs[model].sum(1).mean(),
                            loss=loss[model].mean(),
                            **ci(loss[ref] - loss[model]),
                        )
                    )
    # Conditional diagnostics only; all scores above retain negatives.
    ci = bootstrap(d, t["r"][event])
    for task in ("joint", "time", "name"):
        outcome = matrix(truth[event], task)

        def distribution(q, task=task):
            prob = matrix(q[event], task)
            return prob / prob.sum(1, keepdims=True)

        m = {k: distribution(q) for k, q in p["strict"].items()}
        for model, ref in comparisons:
            if task == "time":
                continue
            rows.append(
                dict(
                    task="conditional_" + task,
                    scope="actual",
                    model=model,
                    ref=ref,
                    n=event.sum(),
                    loss=errors(m[model], outcome).mean(),
                    **ci(errors(m[ref], outcome) - errors(m[model], outcome)),
                )
            )


def alarms(d, t, y, p, rows):
    truth = targets(t, y)
    n = len(truth)
    r, seq, tick = t["r"], t["seq"], t["tick"]
    risks = {k: q.sum((1, 2)) for k, q in p.items()}
    for task in ("joint", "name", "team", "near"):
        outcome = matrix(truth, task)
        forecasts = {k: matrix(q, task) for k, q in p.items()}
        levels = (0, 0.1, 0.15, 0.2, 0.25, 0.3) if task == "team" else (0, 0.05, 0.08, 0.10, 0.15, 0.2)
        for model in ("reference", "timed", "nav_gate", "nav", "nav_pooled"):
            if task == "team" and model in ("nav_gate", "nav"):
                continue
            q = forecasts[model]
            best = q.argmax(1)
            top = q.max(1)
            correct = outcome[np.arange(n), best].astype(bool)
            for cut in levels:
                ix = first(seq, tick, top, top >= cut)
                if len(ix) < 10:
                    continue
                good = ix[correct[ix]]
                rows.append(
                    dict(
                        task="first_" + task,
                        model=model,
                        cut=cut,
                        n=len(ix),
                        available=len(np.unique(seq)),
                        possible=len(np.unique(seq[outcome.any(1)])),
                        events=outcome[ix].sum(),
                        hits=len(good),
                        false=len(ix) - len(good),
                        early=y["early"][ix].sum(),
                        precision=correct[ix].mean(),
                        estimate=top[ix].mean(),
                        lead=np.median(t["lead"][good]) / 64 if len(good) else np.nan,
                        impact=np.median(t["lag"][good]) / 64 if len(good) else np.nan,
                        solo=y["solo"][good].sum(),
                        helped=y["live_answer"][good].sum(),
                        won=y["win"][good].sum(),
                        **bootstrap(d, r[ix])(correct[ix] - top[ix]),
                    )
                )
        if task == "team":
            continue
        # Fix the clock with either a held team forecast or the
        # first possible step. Never condition on future events.
        for tag, mask in dict(
            prior10=forecasts["reference"].max(1) >= 0.1,
            nav10=forecasts["nav_gate"].max(1) >= 0.1,
            steps=t["reported"],
            team=risks["shared"] >= 0.20,
            both=t["reported"] & (risks["shared"] >= 0.20),
            onset=t["onset"].any(1),
        ).items():
            ix = first(seq, tick, risks["shared"], mask)
            if len(ix) < 10:
                continue
            ci = bootstrap(d, r[ix])
            for model, ref in (
                ("timed", "shared"),
                ("timed", "reference"),
                ("shared", "body"),
                ("shared", "face"),
                ("shared", "timing"),
                ("nav", "face"),
                ("nav", "reference"),
                ("nav", "blind"),
                ("nav", "range"),
                ("nav_gate", "reference"),
            ):
                if tag in ("prior10", "nav10") and (model, ref) != ("nav_gate", "reference"):
                    continue
                a = forecasts[model][ix].argmax(1)
                b = forecasts[ref][ix].argmax(1)
                yes = outcome[ix, a].astype(bool)
                old = outcome[ix, b].astype(bool)
                rows.append(
                    dict(
                        task="fixed_" + task,
                        scope=tag,
                        model=model,
                        ref=ref,
                        n=len(ix),
                        events=outcome[ix].sum(),
                        hits=yes.sum(),
                        base_hits=old.sum(),
                        false=(~yes).sum(),
                        switched=(a != b).sum(),
                        added=(yes & ~old).sum(),
                        lost=(old & ~yes).sum(),
                        estimate=forecasts[model][ix, a].mean(),
                        precision=yes.mean(),
                        **ci(yes.astype(float) - old),
                    )
                )


def examples(d, t, y, p, model):
    pred = p[model].sum(1)
    pick = pred.argmax(1)
    correct = (t["team"][np.arange(len(pick)), pick] == t["actor"]) & y["contact"]
    ref = p["reference"].sum(1).argmax(1)
    score = pred.max(1)
    ix = first(t["seq"], t["tick"], score, t["reported"] & (score >= 0.1))
    for tag, sel in dict(
        switch=correct & (pick != ref),
        success=correct,
        wrong=y["contact"] & ~correct,
        early=y["early"],
        absent=~y["contact"] & ~y["early"],
    ).items():
        ids = ix[sel[ix]]
        if not len(ids):
            continue
        k = ids[score[ids].argmax()]
        meta = d.iloc[t["r"][k]]
        print(
            model,
            tag,
            meta["map"],
            meta["round"],
            t["tick"][k],
            "heard",
            t["team"][k, t["heard_now"][k]] + 1,
            "slot",
            t["team"][k, pick[k]] + 1,
            "prior",
            t["team"][k, ref[k]] + 1,
            "p",
            round(score[k], 3),
            "near,far",
            p[model][k, :, pick[k]].round(3),
            "lead/hp/actor/shoot/ally/fall",
            *(t[a][k] for a in ("lead", "lag")),
            1 + t["actor"][k],
            *(t[a][k] for a in ("self_fire", "other", "fall")),
        )


def main():
    d, t, y = prepare()
    cues(d, t)
    team = features(d, t)
    p = predict(d, t, y, team)
    rows = []
    score(d, t, y, p, rows)
    alarms(d, t, y, p["strict"], rows)
    for model in ("timed", "nav_gate"):
        examples(d, t, y, p["strict"], model)
    pd.DataFrame(rows).to_csv(OUT / "ilmeniteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
