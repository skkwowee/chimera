"""Pectolite. Which opponent could acquire a line during the next second?

Spectator development. Use Bustamite's 6,936 first missed gun reports
by living shooters 1..16 ticks after their own opposing kill. At the
end of that miss forecast the first incoming opposing gun damage source
over 64 ticks or round end including no damage. Divide same-tick ties.
Overlaps are retained. First uses earliest eligible clock in each round.

Base reproduces Wollastonite's Group. Predict the chance of damage, then
allocate it across surviving rivals with a conditional logit. Keep 12
common resource and post-kill predictors, with separate gate coefficients
for other features by potential exposure. Potential means an open static
wall ray now even through smoke, or some projected smoke-adjusted ray.
Check rival eye to shooter head, torso and shoulders. Base projects 16
and 32 ticks from a pose up to eight ticks old. Six instead projects to
8, 16, 24, 32, 48 and 64 ticks after the miss, including pose age in
displacement and using all six checks to define potential. Combined adds
peak incoming alignment and proximity for each rival over their open
horizons. This recalculates bearing and distance between projected players,
holding each heading fixed. It does not predict a future aim adjustment.

Reuse the last observed stride over 8..24 ticks. Ignore strides above
five units per tick and missing strides. Keep stance and smoke fixed.
Stop a player at their initial position if eye or torso travel over one
unit crosses a static wall. No hull, acceleration, dynamic obstruction or
smoke holes. Lines are estimated opportunities. No claim about perception,
intention or causal effects. Controls refit. Unaged measures all Combined
horizons from the pose. Reverse negates travel. Actor moves only the
shooter and Rival only the opponents. Rotate cycles only predicted ray
masks within the living rivals. Short uses the first four age-corrected
horizons. Narrow holds Base's partition for Combined. Pool reduces Six
to any, early (8..24), late (32..64), and average projected exposure.

Joint Brier sums squared errors for ten slots and no hit. Gate scores
any incoming opposing firearm injury. Shared fixes Combined's damage
probability and varies source assignment. Conditional Brier and top
source error restrict to observed damage. Death and shooter-side Win
integrate forecasts against Bustamite's common resource and candidate
models fitted on training outcomes. Keep the same base candidate inputs
for pricing all variants. Direct predicts those outcomes from Combined
gate inputs. No future flags at scoring.

Strict excludes both teams, event and map. Teams allows same map, Maps
excludes map only. Covered requires no potential per Base. New means
Covered with a potential line under Six. Aged uses pose age at least
four ticks. Positive differences favor the second model. Intervals use
10,000 whole-series resamples at fixed forecasts, exploratory. Calibration
and alarms give predicted then observed credit. ECE uses weighted absolute
top-source calibration gaps at cut points .10, .25, .50 and .75. Along
gives total hit credit for sources with a projected ray. At first crossing per
round name the highest-risk source on that tick. Any tied source counts
as a hit for alerts. Median lead is seconds at 64 Hz on correct calls.
"""

from pathlib import Path

import bustamitecue16 as f
import numpy as np
import pandas as pd
from bustamitecue16 import choice, development, e, g, m, p, position
from schefferitecue16 import poses
from schefferitestride16 import clouds_at
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import obscured

HORIZONS = (8, 16, 24, 32, 48, 64)


def motion(b):
    x, past, rival, start = poses(b)
    delta = (x[:, :, :3] - past[:, :, :3]) / b["pose_lag"].clip(1)[:, None, None]
    delta[np.linalg.norm(delta, axis=2) > 5] = 0
    own = (np.arange(10)[None, :] == b["actor"][:, None])[:, :, None]
    directions = dict(forward=delta, reverse=-delta, actor=delta * own, rival=delta * (~own), unaged=delta)
    smoke = clouds_at(b, start, 0)
    steps = [(key, dt) for key in directions for dt in HORIZONS]
    rays = np.zeros((len(steps), len(x), 10, 4), bool)
    projection = np.zeros((len(steps), len(x), 10, 2), dtype="f")
    view = position(x[:, None], 0)[1]
    for name, ix in b["frame"].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        row, u = np.where(rival[ix])
        r = ix[row]
        player = b["actor"][r]
        origin = x[ix, :, :3]
        eye0 = origin.copy()
        body0 = origin.copy()
        h = 64 - 18 * x[ix, :, 11]
        t = 45 - 14 * x[ix, :, 11]
        eye0[:, :, 2] += h
        body0[:, :, 2] += t
        for z, (key, dt) in enumerate(steps):
            elapsed = dt if key == "unaged" else dt + b["pose_age"][ix, None, None]
            eyes = (origin + elapsed * directions[key][ix]).astype("f")
            bodies = eyes.copy()
            eyes[:, :, 2] += h
            bodies[:, :, 2] += t
            q, k = np.where(np.linalg.norm(eyes - eye0, axis=2) > 1)
            if len(q):
                valid = clear(scene, eye0[q, k], eyes[q, k]) & clear(scene, body0[q, k], bodies[q, k])
                a, c = q[~valid], k[~valid]
                eyes[a, c] = eye0[a, c]
                bodies[a, c] = body0[a, c]
            src = eyes[row, u]
            dst = bodies[row, player]
            vec = dst - src
            offset = np.stack([-vec[:, 1], vec[:, 0], np.zeros(len(r), "f")], axis=1)
            offset *= 12 / np.linalg.norm(offset, axis=1, keepdims=True).clip(1)
            for col, end in enumerate((dst, eyes[row, player], dst + offset, dst - offset)):
                rays[z, r, u, col] = clear(scene, src, end) & ~obscured(smoke, r, src, end)
            dist = np.linalg.norm(vec, axis=1).clip(1)
            angle = np.rad2deg(np.arccos(((vec * view[r, u]).sum(1) / dist).clip(-1, 1)))
            projection[z, r, u] = np.c_[np.exp(-angle / 6), np.exp(-dist / 700)]
        del mesh, scene, tri
    return {
        key: (a, c)
        for key, a, c in zip(
            directions, np.split(rays, len(directions)), np.split(projection, len(directions)), strict=True
        )
    }


def designs(b):
    named, aggregate = f.dataset(b)
    frames = motion(b)
    w = named["static"]
    raw = aggregate["static"]
    wall = w[:, :, 22].astype(bool).any(1)
    original = wall | b["future"].any(1)
    core = b["forms"]["resources"]
    np.testing.assert_array_equal(raw[:, :12], core)
    designs = {}

    def build(key, local, v, potential):
        x = np.c_[core, v[:, 12:] * potential[:, None], v[:, 12:] * (~potential)[:, None]]
        designs[key] = (x, local)

    build("base", named["projected"], aggregate["projected"], original)
    danger, focus, close, pressure = w[:, :, :4].transpose(2, 0, 1)

    def lane(z):
        c = z.any(2)
        return np.stack((c, z.mean(2), danger * c, close * c, focus * c, pressure * c), axis=2)

    def model(key, z, bear, dynamic=True, keep=False, pool=False):
        live = z.any(3)
        expanded = wall | live.any((0, 2))
        blocks = [lane(v) for v in z]
        if pool:
            blocks = [lane(z.any(0)), lane(z[:3].any(0)), lane(z[3:].any(0)), np.mean(np.stack(blocks), 0)]
        if dynamic:
            aim = bear[:, :, :, 0]
            near = bear[:, :, :, 1]
            blocks.append(np.stack((live, live * aim, live * near, live * aim * near), axis=3).max(0))
        local = np.concatenate([w, *blocks], axis=2)
        v = np.column_stack([raw, *[block.max(1) for block in blocks]])
        build(key, local, v, original if keep else expanded)

    z, bear = frames["forward"]
    model("six", z, bear, dynamic=False)
    model("combined", z, bear)
    model("narrow", z, bear, keep=True)
    model("pool", z, bear, dynamic=False, pool=True)
    model("short", z[:4], bear[:4])
    for key in ("reverse", "actor", "rival", "unaged"):
        model(key, *frames[key])
    enemy = b["enemy"]
    order = np.argsort(~enemy, axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    i = np.arange(len(w))[:, None]
    other = order[i, (rank - 1) % enemy.sum(1, keepdims=True).clip(1)]
    swapped = z[:, i, other] & enemy[None, :, :, None]
    np.testing.assert_array_equal(swapped.sum(2), z.sum(2))
    model("rotate", swapped, bear)
    live = z.any(3)
    b["covered"] = ~original
    b["new_window"] = ~original & live.any((0, 2))
    b["delay"] = np.where(live.any(0), np.array(HORIZONS)[live.argmax(0)], 999)
    print("new", b["new_window"].sum(), "hits", b["hit"][b["new_window"]].sum(), flush=True)
    return designs


def fit(b, designs, cv, wide):
    n = len(b["r"])
    truth = b["truth"]
    hit = b["hit"]
    enemy = b["enemy"]
    branch = np.zeros((n, 11, 2))
    direct = np.zeros((n, 2))
    for tr, te in zip(*cv, strict=True):
        branch[te] = f.prices(b, b["forms"]["resources"], tr, te)["source"]
    forecasts = {}
    for key, (z, w) in designs.items():
        if not wide and key not in ("base", "six", "combined", "unaged", "rotate"):
            continue
        assigned = np.zeros_like(truth)
        gate = np.zeros(n)
        for tr, te in zip(*cv, strict=True):
            test = te & enemy.any(1)
            train = tr & hit
            x, std = m.transform(z, tr)
            gate[test] = m.expit(std(z[test]) @ m.logistic(x, hit[tr], penalty=120))
            if key == "combined":
                coef = np.column_stack([m.logistic(x, v, penalty=120) for v in b["y"][tr, 3:5].T])
                direct[te] = m.expit(std(z[te]) @ coef)
            model = choice(w[train], truth[train], enemy[train], 10)
            assigned[test] = model(w[test], enemy[test])
        np.testing.assert_allclose(assigned.sum(1), enemy.any(1), atol=1e-7)
        assert not np.any(assigned[~enemy]) and np.all(gate[enemy.any(1)] > 0)
        joint = np.c_[1 - gate, assigned * gate[:, None]]
        np.testing.assert_allclose(joint.sum(1), 1)
        forecasts[key] = (assigned, joint, (joint[:, :, None] * branch).sum(1))
        print(key, round(float(((joint - np.c_[~hit, truth]) ** 2).sum(1).mean()), 7), flush=True)
    return forecasts, direct


def alarm(rows, b, forecasts, name, scope, eligible):
    q = forecasts[name][1][:, 1:]
    ids = np.arange(len(q))
    who = q.argmax(1)
    pr = q.max(1)
    y = b["truth"][ids, who]
    for cut in (0.25, 0.5):
        idx = e.first_crossing(b, np.where(eligible, pr, 0), cut)
        if not len(idx):
            continue
        ok = y[idx] > 0
        wrong = b["hit"][idx] & ~ok
        missing = ~b["hit"][idx]
        rows.append(
            dict(
                panel="alarm",
                split="strict",
                scope=scope,
                design=name,
                endpoint="source",
                n=len(idx),
                threshold=cut,
                one=pr[idx].mean(),
                two=y[idx].mean(),
                hits=ok.sum(),
                wrong=wrong.sum(),
                no_hit=missing.sum(),
                rounds=len(np.unique(b["r"][eligible])),
                median_s=np.median(b["events"][idx[ok], 1]) / 64 if ok.any() else np.nan,
            )
        )
        if scope == "new" and name == "combined" and cut == 0.25:
            for flag, mask in (("hit", ok), ("wrong", wrong), ("no_hit", missing)):
                z = idx[mask]
                if not len(z):
                    continue
                ref = forecasts["base"][1][ids, who + 1]
                i = z[np.argmax((pr - ref)[z])]
                row = b["frame"].iloc[i]
                print(
                    "replay",
                    flag,
                    row.series,
                    row.demo,
                    row["round"],
                    b["t"][i],
                    g.slot(b["actor"][i]),
                    g.slot(who[i]),
                    "actual",
                    [g.slot(k) for k in np.flatnonzero(b["truth"][i])],
                    "age",
                    b["pose_age"][i],
                    "horizon",
                    b["delay"][i, who[i]],
                    "risk",
                    ref[i],
                    pr[i],
                    "events",
                    b["events"][i],
                    "won",
                    bool(b["y"][i, 4]),
                    flush=True,
                )


def report(rows, b, split, forecasts, direct):
    hit = b["hit"]
    truth = b["truth"]
    target = np.c_[~hit, truth]
    ids = np.arange(len(hit))
    loss = {}
    conditional = {}
    effects = {"direct": (direct - b["y"][:, 3:5]) ** 2}
    gate = 1 - forecasts["combined"][1][:, 0]
    for name, (v, joint, value) in forecasts.items():
        top = truth[ids, v.argmax(1)]
        conditional[name] = np.c_[((v - truth) ** 2).sum(1), 1 - top]
        shared = np.c_[1 - gate, gate[:, None] * v]
        loss[name] = np.c_[
            ((joint - target) ** 2).sum(1), (joint[:, 0] - target[:, 0]) ** 2, ((shared - target) ** 2).sum(1)
        ]
        effects[name] = (value - b["y"][:, 3:5]) ** 2
        if split != "strict" or name not in ("base", "six", "combined", "pool"):
            continue
        pr = joint[:, 1:].max(1)
        g.summarize(
            rows,
            b["frame"],
            "calibration",
            split,
            "all",
            name,
            ["gate", "top", "death", "win"],
            np.c_[1 - joint[:, 0], pr, value],
            np.c_[hit, top, b["y"][:, 3:5]],
        )
        bins = np.digitize(pr, [0.1, 0.25, 0.5, 0.75])
        gaps = np.bincount(bins, weights=top - pr, minlength=5)
        rows.append(
            dict(
                panel="ece",
                split=split,
                scope="all",
                design=name,
                endpoint="top",
                n=len(ids),
                one=abs(gaps).sum() / len(ids),
            )
        )
        for scope, valid in (("all", np.ones(len(hit), bool)), ("covered", b["covered"]), ("new", b["new_window"])):
            alarm(rows, b, forecasts, name, scope, valid)
    scopes = dict(
        all=ids, first=e.first(b, ids), covered=np.flatnonzero(b["covered"]), new=np.flatnonzero(b["new_window"])
    )
    if split == "strict":
        scopes.update(
            multi=np.flatnonzero(b["multi"]),
            aged=np.flatnonzero(b["pose_age"] >= 4),
            potential=np.flatnonzero(~b["covered"]),
        )
    for scope, idx in scopes.items():
        arms = [
            (name, "combined")
            for name in ("base", "six", "reverse", "rotate", "unaged", "short", "rival", "actor", "narrow", "pool")
        ]
        if scope in ("all", "first", "covered"):
            arms += [("base", "six"), ("base", "pool")]
        p.score(rows, b, split, scope, idx, arms, loss, ["joint", "gate", "shared"], "damage")
        p.score(rows, b, split, scope, idx[hit[idx]], arms, conditional, ["brier", "error"], "conditional")
        p.score(rows, b, split, scope, idx, arms + [("direct", "combined")], effects, ["death", "win"], "consequence")
        if split == "strict":
            rows.append(
                dict(
                    panel="cohort",
                    scope=scope,
                    split=split,
                    design="observed",
                    endpoint="damage",
                    n=len(idx),
                    hits=hit[idx].sum(),
                    along=(truth[idx] * (b["delay"][idx] <= 64)).sum(),
                    death=b["y"][idx, 3].sum(),
                    wins=b["y"][idx, 4].sum(),
                )
            )


def main():
    d = development()[0]
    b = p.sample(d)
    forms = designs(b)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        bank = fit(b, forms, cv, split == "strict")
        report(rows, b, split, *bank)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "pectolitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
