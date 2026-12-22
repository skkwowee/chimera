"""Ferberite. Can movement open the same point on a fallen ally's line?

Development replay only. Use Hausmannite's spectator cohort and event
definitions. At a wound cutoff, a nearby recent friendly shooter sees
one estimated rival and is gun-killed by them within half a second.
Consider each quiet responder without sampled sight at impact and
16 ticks earlier. Retain one impact per responder and fallen ally.
Read at the first regular four-tick sample at or after death, and
separately 16 or 32 ticks later. Require both responder and killer
alive, round open and no estimated sight by that responder to the
same rival yet. No rival state or identity enters the forecast.
This selection cannot trigger live advice.

Freeze eight probes at 96 to 1800 units along the fallen shooter's
final sampled gaze. Use static walls and smoke at the current reading
from both positions. Cover requires a new shared point 16 ticks later
caused by changing the responder's eye position, while both responder
and rival are still alive, the round still open and no sampled sight
to that rival so far (Open). Fixing smoke isolates position change.
All earlier sightings and competing events remain in the denominator.
Same requires at least one identical newly shared probe in forecast
and target. Rotations by 90, 180 and 270 degrees hold speed constant.
Point rows show forward minus variant hit rate per opportunity, and
precision and recall for each variant. Different variants issue
different numbers of calls. Both_choices restricts to a forward
projection and at least one positive rotated projection.

At 16 ticks, separately ask if a new probe is shared within 20 degrees
of gaze without flash. Moved uses the new eye and reading orientation,
Turn the reading eye and new orientation, Both the new eye and new
orientation. All require Open. New means not already aligned at
that probe at the reading. These are descriptive swaps only. Arrival
includes existing coverage. Realized phases are spectator outcomes.
The actual later pose never enters a forecast feature.

In an exploratory follow-up prompted by early contacts among Cover
misses, Advance means either sight by 16 ticks or Cover then. Contact
means Advance plus sight by 64 ticks. This composite is a replay
marker for crossing or already contacting. It cannot identify which
specific probe was involved in early contact. Its lead time uses the
earlier observed contact if present. Evaluate the hypotheses separately.

Line means first estimated same-rival screen by 64 ticks from reading.
Ordered requires a first firearm shot after the reading strictly after
Line and within 32 ticks of it by that deadline. Late additionally
requires Line strictly after tick 16. Bridge combines Cover and
Late_line. New_line combines Both and Late_line. Trade, gun damage
and survival extend to 96 ticks from ally death or earlier round end.
Safe requires Ordered and survival. Win is per responder. Screens
include framing, static geometry, smoke and flash estimates. Forecast
features use public counts, friendly states, static probes and
anonymous sound estimates only. No perception, targeting or causal
effect can be verified.

Endpoint is Hausmannite Gun, including current coverage and a 32-tick
projected endpoint. Static drops endpoint features. No_sound removes
the anonymous gunfire features from Endpoint. Follow adds to Static
a horizontal trajectory at recent velocity capped at 256 units per
second, stopping 12 units before walls. At 8, 16, 24, 32, 48 and
64 ticks summarize newly shared probes and facing alignment with
unchanged yaw. Multi adds the path to Endpoint. Short adds the eight
16-tick gain flags to Static. Turn projects yaw at fixed position,
Both projects yaw and movement, clipping yaw change at 45 degrees.
Prior substitutes the shooter's aim 32 ticks before impact. Alternatives
averages eight equal-speed paths at 45-degree increments. Choice
adds the selected path's deviation from this mean.

At +16, Via forecasts early sight and closure without sight, then
movement or orientation events given Open. Use a pooled conditional
head with four states and integrate the predicted probabilities.
Actual states enter training only. Force known structural outcomes.
Primary compares Multi to Endpoint on Cover. Other comparisons are
exploratory. Strict excludes both teams, event and map. Teams allows
map. Maps excludes map alone. Fit Tantalite ridge logistic models
using Hausmannite scales. Brier gain is reference minus model, with
5,000 whole-series resamples at fixed predictions. First takes earliest
qualifying death in each round. Calls take first crossing, highest
score then row. Lead in seconds on hits. For Cover this is the fixed
quarter-second checkpoint, not a measured instant of crossing. Examples
use absolute impact tick, offsets at 64 Hz and one-based friendly slots.

"""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from columbiteview16 import TriangleMesh, clear, clouds, eye, obscured, rtcore_scene
from hausmanniteview16 import (
    OUT,
    bootstrap,
    design,
    events,
    features,
    first,
    folds,
    history,
    load,
    logits,
    norm,
    pose,
    ray,
    read,
    subset,
    unit,
    wrap,
)
from maghemiteview16 import integrate, normalize, scale, scenario
from scipy.special import expit

FILE = OUT / "ferberiteview.csv"
AGES = (0, 16, 32)
TIMES = np.array([8, 16, 24, 32, 48, 64])
DIST = np.array([96, 192, 320, 480, 640, 896, 1280, 1800])
LIMIT = np.cos(np.deg2rad(20))


def prepare():
    ds = load()
    d = ds[0]
    z = read()
    q = design(ds, z)
    bank = history(q, z)
    pieces = []
    for age in AGES:
        at = q["clock"] + age
        actor = pose(bank, q, at, q["i"])
        opp = pose(bank, q, at, q["opponent"])
        active = (q["loss"] > at) & (q["foe_loss"] > at) & (q["remaining"] > at) & (q["line"] > at)
        good = active & (actor[:, 5] > 0) & (opp[:, 5] > 0)
        pieces.append(subset(dict(q, when=at, delay=at - q["clock"]), good))
    t = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    bank = history(t, z)
    y = events(ds, t)
    x = features(ds, t, z, bank)
    print("cutoffs", len(t["r"]), flush=True)
    designs = geometry(d, t, y, x, bank, z)
    return d, t, y, designs


def paths(scene, a, velocity):
    """Trace one horizontal movement vector through a wall once and sample before it."""
    step = velocity.copy()
    step[:, 2] = 0
    step *= 256 / norm(step).clip(256)[:, None]
    wall = scene.run(np.ascontiguousarray(a, dtype="f"), np.ascontiguousarray(step, dtype="f"), query="DISTANCE")
    ratio = np.where(norm(step) > 0, (wall - 12 / norm(step).clip(1)).clip(0, 1), 0)
    scales = np.minimum(TIMES[None, :] / 64, ratio[:, None])
    return a[:, None, :] + scales[:, :, None] * step[:, None, :]


def visibility(scene, cloud, ix, points, position):
    repeat = len(DIST)
    count = position.shape[1]
    origin = np.repeat(position.reshape(-1, 3), repeat, axis=0)
    end = np.broadcast_to(points[:, None, :, :], (len(ix), count, repeat, 3)).reshape(-1, 3)
    hit = clear(scene, origin, end)
    slots = np.repeat(ix, count * repeat)
    hit &= ~obscured(cloud, slots, origin, end)
    return hit.reshape(len(ix), count, repeat)


def angular(points, position, heading):
    targets = unit(points[:, None, :, :] - position[:, :, None, :])
    return (targets * heading[:, :, None, :]).sum(3)


def summarize_path(visible, start, cos):
    entered = visible & ~start[:, None, :]
    aligned = visible & (cos > LIMIT)
    sharp = visible * np.exp(20 * (cos - 1))
    result = []
    for mask in (entered, aligned):
        at = mask.any(2)
        result.extend(
            [at.mean(1), at[:, :2].mean(1), mask[:, :, :4].mean((1, 2)), np.where(at, 1.0 - TIMES / 80, 0).max(1)]
        )
    result.extend(
        [sharp[:, :2].max((1, 2)), sharp.max((1, 2)), (sharp * entered).max((1, 2)), (aligned & entered).any((1, 2))]
    )
    return np.column_stack(result)


def geometry(d, t, y, x, bank, z):
    at = t["when"]
    i, j, u = t["i"], t["j"], t["u"]
    n = len(at)
    player = pose(bank, t, at, i)
    past = np.where(at >= 12, at - 12, -16)
    prior = pose(bank, t, past, i)
    dead = pose(bank, t, t["clock"] - 4, j)
    ally = eye(dead)
    aim = ray(dead)
    actor = eye(player)
    heading = ray(player)
    motion = (actor - eye(prior)) * 64 / (at - past)[:, None]
    motion[:, 2] = 0
    # Use the same motion forecast age as Hausmannite. Cap yaw change to 45 degrees.
    diff = wrap(player[:, 3] - prior[:, 3])
    delta = diff[:, None] * TIMES[None, :] / (at - past)[:, None]
    turning = np.repeat(player[:, None, :], len(TIMES), axis=1)
    turning[:, :, 3] += delta.clip(-45, 45)
    turned = ray(turning.reshape(n * len(TIMES), -1)).reshape(n, len(TIMES), 3)
    still = np.broadcast_to(heading[:, None, :], turned.shape)
    f = d.iloc[t["r"]].reset_index(drop=True)
    f["seconds"] = z["sec"][u] + at / 64
    cloud = clouds(f)
    # Held future poses are targets only. Keep smoke frozen at the reading to isolate motion.
    future = pose(bank, t, at + 16, i)
    active = (t["loss"] > at + 16) & (t["remaining"] >= at + 16) & (future[:, 5] > 0)
    future[~active] = player[~active]
    target = eye(future)
    newface = ray(future)
    data = {}
    tests = {
        key: np.zeros((n, len(DIST)), bool) for key in ("start", "base", "moved", "turn", "both", "gain", "actual")
    }
    guesses = {k: np.zeros((n, len(DIST)), bool) for k in ("forward", "back", "left", "right")}
    choices = np.zeros((n, 8, 12))
    for name, ix in f.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a = actor[ix]
        sponsor = ally[ix]
        points = sponsor[:, None] + aim[ix, None] * DIST[None, :, None]
        entry = visibility(scene, cloud, ix, points, sponsor[:, None])
        start = visibility(scene, cloud, ix, points, a[:, None]) & entry
        base = start & (angular(points, a[:, None], heading[ix, None]) > LIMIT)
        for h in range(8):
            theta = h * np.pi / 4
            vx, vy, _ = motion[ix].T
            vel = np.c_[
                vx * np.cos(theta) - vy * np.sin(theta), vx * np.sin(theta) + vy * np.cos(theta), np.zeros(len(ix))
            ]
            pos = paths(scene, a, vel)
            available = visibility(scene, cloud, ix, points, pos) & entry
            stats = summarize_path(available, start[:, 0], angular(points, pos, still[ix]))
            choices[ix, h] = stats
            if h % 2 == 0:
                guesses[("forward", "left", "back", "right")[h // 2]][ix] = available[:, 1] & ~start[:, 0]
            if h == 0:
                repeated = np.broadcast_to(a[:, None], pos.shape)
                paused = np.broadcast_to(start, available.shape)

                def store(key, val, ix=ix):
                    data.setdefault(key, np.zeros((n, val.shape[1])))[ix] = val

                store("turn", summarize_path(paused, start[:, 0], angular(points, repeated, turned[ix])))
                store("both", summarize_path(available, start[:, 0], angular(points, pos, turned[ix])))
                store("half", available[:, 3] & ~start[:, 0])
                store("short", available[:, 1] & ~start[:, 0])
        # Wrong aim uses the same origin and movement with the shooter's older heading.
        old_ray = ray(z["x"][u[ix], 2, j[ix]])
        old_points = sponsor[:, None] + old_ray[:, None] * DIST[None, :, None]
        lead = visibility(scene, cloud, ix, old_points, sponsor[:, None])
        old = visibility(scene, cloud, ix, old_points, a[:, None]) & lead
        moving = paths(scene, a, motion[ix])
        future_old = visibility(scene, cloud, ix, old_points, moving) & lead
        store("prior", summarize_path(future_old, old[:, 0], angular(old_points, moving, still[ix])))
        # Future geometry is scored under three swaps and never feeds forecast features.
        arrived = target[ix, None]
        moved = visibility(scene, cloud, ix, points, arrived) & entry
        tests["start"][ix] = start[:, 0]
        tests["base"][ix] = base[:, 0]
        tests["actual"][ix] = moved[:, 0]
        tests["gain"][ix] = (moved & ~start)[:, 0]
        tests["moved"][ix] = (moved & (angular(points, arrived, heading[ix, None]) > LIMIT))[:, 0]
        tests["turn"][ix] = (start & (angular(points, a[:, None], newface[ix, None]) > LIMIT))[:, 0]
        tests["both"][ix] = (moved & (angular(points, arrived, newface[ix, None]) > LIMIT))[:, 0]
        del mesh, scene, tri
    print("projection difference", (data["half"].any(1) != t["projects"]).sum(), flush=True)
    assert np.array_equal(data["short"], guesses["forward"])
    assert np.array_equal(t["shared"], tests["start"].any(1))
    assert np.array_equal(t["projects"], data["half"].any(1))
    observations(t, y, tests, guesses, active, future)
    data.update(
        follow=choices[:, 0],
        back=choices[:, 4],
        left=choices[:, 2],
        right=choices[:, 6],
        alternatives=choices.mean(1),
        specific=choices[:, 0] - choices.mean(1),
    )
    return inputs(x, data)


def observations(t, y, tests, guesses, active, future):
    at = t["when"]
    seen = t["line"] <= at + 16
    closed = ~seen & (np.minimum.reduce([t["remaining"], t["loss"], t["foe_loss"]]) <= at + 16)
    opened = ~(seen | closed)
    available = opened & active
    base = tests["base"]
    cover = available & tests["gain"].any(1)
    eligible = available & (future[:, 14] <= 0)
    moved = eligible & (tests["moved"] & ~base).any(1)
    turn = eligible & (tests["turn"] & ~base).any(1)
    both = eligible & (tests["both"] & ~base).any(1)
    t.update(
        already=base.any(1),
        seen=seen,
        closed=closed,
        open=opened,
        project=guesses["forward"].any(1),
        offset=guesses["left"].any(1) | guesses["right"].any(1) | guesses["back"].any(1),
        lost_pose=opened & ~active,
    )
    for key, guess in guesses.items():
        t["project_" + key] = guess.any(1)
        t["same_" + key] = (guess & tests["gain"]).any(1) & available
    later = y["line"] & ~seen
    y.update(
        advance=seen | cover,
        contact=(seen | cover) & y["line"],
        cover=cover,
        moved=moved,
        turn=turn,
        both=both,
        arrival=eligible & tests["both"].any(1),
        late_line=later,
        late_ordered=y["ordered"] & later,
        bridge=later & cover,
        new_line=later & both,
        requires_move=both & ~turn,
        requires_turn=both & ~moved,
    )
    assert not (later & ~opened).any()
    print(
        "missing poses",
        t["lost_pose"].sum(),
        "geometry",
        {k: int(y[k].sum()) for k in ("cover", "moved", "turn", "both", "bridge")},
        flush=True,
    )


def inputs(x, data):
    control = np.c_[x["gun"][:, :53], x["gun"][:, -5:]]
    designs = dict(static=control, endpoint=x["gun"], no_sound=x["full"])
    for key in ("follow", "turn", "both", "back", "left", "right", "prior", "alternatives"):
        designs[key] = np.c_[control, data[key]]
    designs["multi"] = np.c_[x["gun"], data["follow"]]
    designs["choice"] = np.c_[control, data["alternatives"], data["specific"]]
    designs["short"] = np.c_[control, data["short"]]
    return designs


TARGETS = (
    "cover",
    "both",
    "line",
    "late_line",
    "ordered",
    "late_ordered",
    "trade",
    "hit",
    "safe",
    "survive",
    "win",
    "bridge",
    "new_line",
    "advance",
    "contact",
)
ROUTE = ("cover", "moved", "turn", "both")
PRIMARY = ("static", "endpoint", "follow", "turn", "multi", "choice", "alternatives")
KEYS = ("cover", "both", "line", "late_line", "ordered", "trade", "win", "advance")


def fit(d, t, y, x, age):
    outcomes = np.column_stack([y[k] for k in TARGETS]).astype(float)
    group, splits = folds(d, t["r"])
    plans = {}
    # Four routes have the same branch structure but different geometric events.
    scope = t["seen"].astype(int) + 2 * t["closed"]
    gates = {}
    for k in ROUTE:
        states = np.where(scope > 0, scope + 1, y[k].astype(int))
        gates[k] = states
    basis = np.tile(6 * np.r_[np.zeros((1, 3)), np.eye(3)][None], (len(group), 1, 1))
    early = np.c_[t["seen"], t["closed"]].astype(float)
    open_state = np.column_stack([y[k] for k in ROUTE]).astype(float)
    for split, parts in splits.items():
        if age != 16 and split != "strict":
            continue
        res = {}
        for a, b in parts:
            tr, te = a[group], b[group]
            assert not (tr & te).any()

            def put(name, values, te=te, res=res):
                out = res.setdefault(name, np.full_like(outcomes, np.nan))
                assert np.isnan(out[te]).all()
                out[te] = values

            mats = {}
            for name, values in x.items():
                if name not in PRIMARY and (split != "strict" or age != 16):
                    continue
                v, w = scale(values, tr, te)
                mats[name] = v, w
                beta = logits(v, outcomes[tr], steps=22)
                put(name, expit(w @ beta))
            if age != 16:
                continue
            v, w = mats["multi"]
            law = normalize(expit(w @ logits(v, early[tr], steps=22)))
            valid = t["open"][tr]
            p = expit(w @ logits(v[valid], open_state[tr][valid], steps=22))
            for j, k in enumerate(ROUTE):
                vals = scenario(v, w, basis, tr, te, gates[k], outcomes)
                vals[:, -2:, TARGETS.index("late_line")] = 0
                vals[:, -2:, TARGETS.index("late_ordered")] = 0
                vals[:, -1, TARGETS.index("line")] = 0
                vals[:, -2, TARGETS.index("line")] = 1
                vals[:, -1, TARGETS.index("ordered")] = 0
                vals[:, -1, TARGETS.index("safe")] = 0
                for label in ("cover", "both", "bridge", "new_line"):
                    vals[:, -2:, TARGETS.index(label)] = 0
                for key in ("advance", "contact"):
                    vals[:, -2, TARGETS.index(key)] = 1
                    vals[:, -1, TARGETS.index(key)] = 0
                    if k == "cover":
                        vals[:, 0, TARGETS.index(key)] = 0
                        vals[:, 1, TARGETS.index(key)] = 1 if key == "advance" else vals[:, 1, TARGETS.index("line")]
                if k in ("cover", "both"):
                    vals[:, 0, TARGETS.index(k)] = 0
                    vals[:, 1, TARGETS.index(k)] = 1
                    joint = "bridge" if k == "cover" else "new_line"
                    vals[:, 0, TARGETS.index(joint)] = 0
                prob = np.c_[law[:, 0] * (1 - p[:, j]), law[:, 0] * p[:, j], law[:, 1:]]
                put("via_" + k, integrate(vals, prob))
        assert all(np.isfinite(q).all() and (q >= -1.0e-8).all() and (q <= 1 + 1.0e-8).all() for q in res.values())
        plans[split] = res
        print(
            age,
            split,
            "cover Brier",
            {name: round(float(((v[:, 0] - outcomes[:, 0]) ** 2).mean()), 6) for name, v in res.items()},
            flush=True,
        )
    return outcomes, plans


def tests(age, all_rows):
    main = [("multi", "endpoint"), ("follow", "turn"), ("follow", "alternatives"), ("endpoint", "static")]
    if not all_rows:
        return main
    refs = [*main, ("follow", "endpoint"), ("follow", "static"), ("choice", "alternatives"), ("choice", "follow")]
    if age == 16:
        refs += [("follow", k) for k in ("back", "left", "right", "prior", "both", "short")]
        refs += [
            ("endpoint", "no_sound"),
            ("via_cover", "multi"),
            ("via_both", "multi"),
            ("via_moved", "via_turn"),
            ("via_cover", "via_turn"),
            ("via_both", "via_turn"),
        ]
    return refs


def summaries(d, t, y, outcomes, p, age, rows):
    r = t["r"]
    idx = first(r, t["tick"] + t["when"], np.zeros(len(r)), r >= 0)
    fst = np.isin(10 * r + t["j"], 10 * r[idx] + t["j"][idx])
    active = t["open"]
    group = dict(
        all=r >= 0,
        first=fst,
        new_only=~t["already"],
        ct=t["side"] == 1,
        t=t["side"] == 0,
        moving=t["speed"] >= 12,
        project=t["project"],
        unfired=~t["volley"],
        blocked=t["blocked"],
        gun=t["gun"],
        step=t["step"],
        alternative=t["offset"],
        both_choices=t["project"] & t["offset"],
    )
    for name, m in group.items():
        if not m.any():
            continue
        meta = dict(age=age, scope=name, n=m.sum())
        rows.append(
            dict(
                kind="counts",
                **meta,
                rounds=len(np.unique(r[m])),
                **{k: a[m].sum() for k, a in y.items()},
                **{k: t[k][m].sum() for k in ("project", "same_forward", "seen", "closed", "open", "already")},
            )
        )
        if name not in ("all", "first") and (age != 16 or m.sum() < 80):
            continue
        ci = bootstrap(d, r[m])
        for split, models in p.items():
            if split != "strict" and name not in ("all", "first"):
                continue
            for model, ref in tests(age, name == "all"):
                if model not in models or ref not in models:
                    continue
                keep = ("cover", "line")
                if name in ("all", "first"):
                    keep = KEYS if name == "all" else ("cover", "both", "line", "late_line", "ordered", "advance")
                if name == "all" and (model, ref) in (
                    ("multi", "endpoint"),
                    ("follow", "turn"),
                    ("via_cover", "multi"),
                    ("via_both", "multi"),
                ):
                    keep = TARGETS
                if model.startswith("via_") and model not in ("via_cover", "via_both"):
                    keep = ("late_line", "late_ordered", "line", "trade")
                if ref in ("left", "right", "back", "prior", "short"):
                    keep = ("cover", "both", "line", "ordered")
                for k in keep:
                    col = TARGETS.index(k)
                    target = outcomes[m, col]
                    a = models[model][m, col]
                    loss = (a - target) ** 2
                    base = (models[ref][m, col] - target) ** 2
                    rows.append(
                        dict(
                            kind="brier",
                            **meta,
                            split=split,
                            target=k,
                            model=model,
                            ref=ref,
                            score=loss.mean(),
                            base=base.mean(),
                            pred=a.mean(),
                            observed=target.mean(),
                            hits=target.sum(),
                            **ci(base - loss),
                        )
                    )
        if name not in ("all", "first", "moving", "both_choices", "new_only"):
            continue
        for key in ("forward", "back", "left", "right"):
            guess = t["project_" + key]
            correct = t["same_" + key]
            all_hits = m & correct
            assert not (correct & ~guess).any()
            # Compare exact point hits on the common opportunity denominator.
            score = correct.astype(float)
            ref = t["same_forward"].astype(float)
            rows.append(
                dict(
                    kind="point",
                    **meta,
                    model=key,
                    target="same",
                    calls=guess[m].sum(),
                    hits=all_hits.sum(),
                    miss=guess[m].sum() - all_hits.sum(),
                    actual=y["cover"][m].sum(),
                    literal=y["cover"][m & guess].sum(),
                    precision=all_hits.sum() / max(guess[m].sum(), 1),
                    recall=all_hits.sum() / max(y["cover"][m].sum(), 1),
                    **ci((ref - score)[m]),
                )
            )
    for name, m in dict(
        eligible=active,
        cover=y["cover"],
        no_cover=active & ~y["cover"],
        movement=y["moved"],
        rotation=y["turn"],
        move_only=y["moved"] & ~y["turn"],
        turn_only=y["turn"] & ~y["moved"],
        both=y["both"],
        neither=active & ~(y["moved"] | y["turn"]),
        new=y["both"] & ~t["already"],
        same=t["same_forward"],
        false_call=t["project"] & ~t["same_forward"],
        early=t["seen"],
        advance=y["advance"],
        early_projection=t["project"] & t["seen"],
        bridge=y["bridge"],
    ).items():
        rows.append(
            dict(
                kind="phase",
                scope=name,
                age=age,
                n=m.sum(),
                rounds=len(np.unique(r[m])),
                **{k: a[m].sum() for k, a in y.items()},
            )
        )


def alerts(d, t, y, models, age, rows):
    r = t["r"]
    clock = t["tick"] + t["when"]
    for target, cuts in (
        ("cover", (0.15, 0.25, 0.35, 0.5)),
        ("advance", (0.25, 0.4, 0.5, 0.6)),
        ("line", (0.20, 0.30, 0.40)),
        ("late_ordered", (0.08, 0.15)),
    ):
        for method in ("multi", "endpoint", "follow"):
            q = models[method][:, TARGETS.index(target)]
            if age == 16:
                for lo, hi in pairwise((0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 1.01)):
                    use = (q >= lo) & (q < hi)
                    if use.any():
                        rows.append(
                            dict(
                                kind="calibration",
                                scope="all",
                                age=age,
                                split="strict",
                                model=method,
                                target=target,
                                cut=lo,
                                n=use.sum(),
                                hits=y[target][use].sum(),
                                pred=q[use].mean(),
                                observed=y[target][use].mean(),
                            )
                        )
            for cut in cuts:
                idx = first(r, clock, q, q >= cut)
                if not len(idx):
                    continue
                hits = idx[y[target][idx]]
                if target == "cover":
                    lead = np.full(len(hits), 0.25)
                elif target == "advance":
                    lead = np.minimum(t["line"][hits] - t["when"][hits], 16) / 64
                else:
                    lead = (t["line" if target == "line" else "answer"][hits] - t["when"][hits]) / 64
                rows.append(
                    dict(
                        kind="call",
                        scope="all",
                        age=age,
                        split="strict",
                        model=method,
                        target=target,
                        cut=cut,
                        n=len(idx),
                        rounds=len(np.unique(r)),
                        hits=len(hits),
                        miss=len(idx) - len(hits),
                        observed=len(hits) / len(idx),
                        pred=q[idx].mean(),
                        lead=np.median(lead) if len(lead) else np.nan,
                        half=(lead >= 0.5).sum(),
                        support=y["safe"][hits].sum(),
                        trade_hits=y["trade"][hits].sum(),
                        late=y["late_line"][hits].sum(),
                        already_seen=t["seen"][hits].sum(),
                        fired=y["ordered"][hits].sum(),
                        contacted=y["line"][hits].sum(),
                    )
                )
                if (age, target, method, cut) != (16, "cover", "multi", 0.25):
                    continue
                for side in (0, 1):
                    ids = idx[t["side"][idx] == side]
                    for label, good in dict(
                        trade=t["same_forward"] & y["trade"] & y["late_line"],
                        reply=t["same_forward"] & y["late_ordered"],
                        miss=~y["cover"],
                        empty=y["cover"] & ~y["line"],
                    ).items():
                        sub = ids[good[ids] & t["project"][ids]]
                        if not len(sub):
                            continue
                        a = sub[np.argmax(q[sub])]
                        desc = d.iloc[r[a]]
                        print(
                            "example",
                            label,
                            desc.pair,
                            desc["map"],
                            desc["round"],
                            t["tick"][a],
                            "CT" if side else "T",
                            "ally,responder",
                            t["j"][a] % 5 + 1,
                            t["i"][a] % 5 + 1,
                            "p",
                            {k: round(float(models[k][a, 0]), 4) for k in ("static", "endpoint", "follow", "multi")},
                            {
                                k: int(t[k][a])
                                for k in (
                                    "death",
                                    "when",
                                    "line",
                                    "answer",
                                    "foe_loss",
                                    "loss",
                                    "same_forward",
                                    "already",
                                )
                            },
                            {k: int(y[k][a]) for k in ("cover", "moved", "turn", "both", "trade", "safe", "win")},
                            flush=True,
                        )


def main():
    d, t, y, x = prepare()
    rows = []
    for age in AGES:
        use = t["delay"] == age
        q, w, v = [subset(obj, use) for obj in (t, x, y)]
        outcomes, p = fit(d, q, v, w, age)
        summaries(d, q, v, outcomes, p, age, rows)
        alerts(d, q, v, p["strict"], age, rows)
    f = pd.DataFrame(rows)
    assert not f.duplicated(["kind", "age", "scope", "model", "target", "split", "ref", "cut"]).any()
    f.to_csv(FILE, index=False, float_format="%.9f")
    print(
        f.query("kind=='brier' and age==16 and split=='strict' and target=='cover' and scope=='all'")[
            ["model", "ref", "score", "base", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
