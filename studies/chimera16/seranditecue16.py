"""Serandite. Whose teammates can engage the next threat?

Spectator, development only. Pectolite's 6,936 first missed gun reports
from living players 1..16 ticks after their own opposing kill. At the end
of that tick predict the first incoming opposing firearm damage source
through 64 ticks or round end. No future eligibility filter. Share credit
for ties. Calls may overlap. First retains earliest clock per round.

Base reproduces Pectolite Combined. Estimate lines from each rival's
eye to the shooter's head, torso and shoulders after +8, +16, +24, +32,
+48 and +64 ticks. Advance from each pose using pose age and velocity
over a preceding 8..24 tick interval. Hold position for missing strides,
speeds over five units per tick or straight eye or torso movement over
one unit blocked by map geometry. Freeze headings, stance and smoke.
Recompute alignment and distance as positions change. Projectors ignore
hulls, acceleration, dynamic cover and smoke holes. Opportunities are
estimates. No inference about perception, attention or causal effects.

Also project both directions between each rival and the shooter's other
living teammates. For these side lines require a clear eye or torso
ray and an unobscured segment to the torso. In each direction record
any line and maximum pressure on such a line, exp(-angle/6-distance/700)
with angle in degrees. Keep per-rival maxima for source assignment and
pool maxima over rivals for the chance of receiving any gun damage.

Through includes side checks at or before ANY projected line from that
same rival to the shooter, equivalently up to the last projected line.
Together requires the same horizon. Early stops at the first line. After
keeps checks at or after any line. Every ignores shooter exposure. Other
cycles side histories among living rivals before applying Through.
Reassign cycles the result afterward, preserving pooled inputs. All use
projected histories available at the miss, never later demo observations.
Pressure from rival to teammate only is Outgoing. Incoming keeps teammate
to rival only. Binary drops both pressure terms, retaining line indicators.
Bare drops map and smoke tests on the side lines. Refit each variant.

Probe is a separate diagnostic. Among clocks with some projected rival
line and a living teammate, choose the rival with highest peak pressure
on the shooter across open horizons. Race the first firearm damage in
either direction between that rival and the shooter against the first
such exchange with a shooter's teammate, same 64 tick limit. Ignore
unrelated fights. Ties count as neither. Probe fits binary logits on
this subset with current rival state, projected lines, alignment and
resource context. Append side terms for the chosen rival only.

Joint Brier sums all ten source slots plus no hit. Shared holds Through's
any-hit forecast fixed. Conditional and top source error are evaluated
on actual hits. Integrate the forecasts against Bustamite's common
training-only prices for shooter death and shooter-side round victory.
Direct uses Through's aggregate inputs instead. Positive differences favor
second model. Strict excludes teams, event and map. Teams allows same map.
Maps excludes only map. Series intervals resample 10,000 times with
forecasts fixed. Unadjusted, exploratory. Calibration and alarms show
forecast and observed credit. Use highest probability at first threshold
crossing in each round. Any tied correct source counts as an alert hit.
Median lead is seconds at 64 Hz on hits.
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
    ally = (x[:, :, 5] > 0) & ~rival & ~own[:, :, 0]
    at = (100 * b["r"][:, None] + np.arange(10)[None, :]) * 10**7 + b["t"][:, None]
    events = f.k.events()["dead"]
    ii = np.searchsorted(events, at, side="right") - 1
    ally &= ~((ii >= 0) & (at - events[ii.clip(0)] <= b["pose_age"][:, None]))
    assert not np.any(ally & (np.arange(10)[None, :] // 5 != b["actor"][:, None] // 5))
    side = np.zeros((len(HORIZONS), len(x), 10, 4), "f")
    bare = np.zeros_like(side)
    smoke = clouds_at(b, start, 0)
    rays = np.zeros((len(HORIZONS), len(x), 10, 4), bool)
    projection = np.zeros((len(HORIZONS), len(x), 10, 2), dtype="f")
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
        rr, victim, friend = np.where(rival[ix, :, None] & ally[ix, None, :])
        movers = ix[rr]
        for z, dt in enumerate(HORIZONS):
            elapsed = dt + b["pose_age"][ix, None, None]
            eyes = (origin + elapsed * delta[ix]).astype("f")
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
            # directed ally and rival rays, static smoke
            for d, (i, j) in enumerate(((victim, friend), (friend, victim))):
                s0 = eyes[rr, i]
                e0 = bodies[rr, j]
                exposed = (clear(scene, s0, e0) | clear(scene, s0, eyes[rr, j])) & ~obscured(smoke, movers, s0, e0)
                vec = e0 - s0
                span = np.linalg.norm(vec, axis=1).clip(1)
                theta = np.rad2deg(np.arccos(((vec * view[movers, i]).sum(1) / span).clip(-1, 1)))
                pressure = np.exp(-theta / 6 - span / 700)
                np.maximum.at(bare[z, :, :, 2 * d], (movers, victim), 1.0)
                np.maximum.at(bare[z, :, :, 2 * d + 1], (movers, victim), pressure)
                np.maximum.at(side[z, :, :, 2 * d], (movers, victim), exposed)
                np.maximum.at(side[z, :, :, 2 * d + 1], (movers, victim), exposed * pressure)
        del mesh, scene, tri
    return rays, projection, side, bare, ally


def rival_probe(b, ally, live, bear, local, variants):
    threat = live * bear[:, :, :, 0] * bear[:, :, :, 1]
    v = np.where(live.any(0), threat.max(0), -1).argmax(1)
    u = b["actor"]
    ids = np.arange(len(u))
    use = ally.any(1) & live.any((0, 2))
    b.update(probe=use, priority=v, threat=threat.max(0))
    # Opposing exchanges only. Later events enter these labels, never inputs.
    clock = f.k.events()
    at = 100 * b["r"][:, None]
    who = np.arange(10)[None, :]

    def first(src, dst):
        return p.forward(clock, (at + 10 * src + dst) * 10**7 + b["t"][:, None], "pair")

    dealt = first(v[:, None], who)
    taken = first(who, v[:, None])
    duel = np.minimum(dealt, taken)
    actor = duel[ids, u]
    other = np.where(ally, duel, 999).min(1)
    labels = np.c_[(other <= 64) & (other < actor), (actor <= 64) & (actor < other), dealt[ids, u] <= 64] * 1.0
    b.update(race=labels, race_lags=np.c_[actor, other])
    summary = np.c_[b["forms"]["resources"], local[ids, v], ally.sum(1), b["enemy"].sum(1)]
    probes = {"base": summary}
    for key, val in variants.items():
        probes[key] = np.c_[summary, val[ids, v]]
    print(
        "priority",
        use.sum(),
        "exchanges",
        labels[use].sum(0),
        "ties",
        np.sum(use & (other <= 64) & (actor == other)),
        flush=True,
    )
    return probes


def designs(b):
    named, aggregate = f.dataset(b)
    z, bear, side, bare, ally = motion(b)
    w = named["static"]
    raw = aggregate["static"]
    wall = w[:, :, 22].astype(bool).any(1)
    core = b["forms"]["resources"]
    np.testing.assert_array_equal(raw[:, :12], core)
    danger, focus, close, pressure = w[:, :, :4].transpose(2, 0, 1)

    def lane(z):
        c = z.any(2)
        return np.stack((c, z.mean(2), danger * c, close * c, focus * c, pressure * c), axis=2)

    live = z.any(3)
    potential = wall | live.any((0, 2))
    aim = bear[:, :, :, 0]
    near = bear[:, :, :, 1]
    blocks = [lane(v) for v in z] + [np.stack((live, live * aim, live * near, live * aim * near), axis=3).max(0)]
    local = np.concatenate([w, *blocks], axis=2)
    v = np.column_stack([raw, *[block.max(1) for block in blocks]])
    gate = np.c_[core, v[:, 12:] * potential[:, None], v[:, 12:] * (~potential)[:, None]]
    forms = {"base": (gate, local)}
    enemy = b["enemy"]
    order = np.argsort(~enemy, axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    ids = np.arange(len(w))[:, None]
    other = order[ids, (rank - 1) % enemy.sum(1, keepdims=True).clip(1)]
    swapped = side[:, ids, other] * enemy[None, :, :, None]
    np.testing.assert_allclose(swapped.sum(2), side.sum(2), atol=1.0e-6)
    mask = live[:, :, :, None]

    def before(history):
        return (np.maximum.accumulate(history, axis=0) * mask).max(0)

    through = before(side)
    reassign = through[ids, other] * enemy[:, :, None]
    np.testing.assert_array_equal(reassign.max(1), through.max(1))
    first = mask & (np.cumsum(mask, axis=0) == 1)
    variants = dict(
        through=through,
        other=before(swapped),
        reassign=reassign,
        together=(side * mask).max(0),
        after=(np.maximum.accumulate(side[::-1], axis=0)[::-1] * mask).max(0),
        early=(np.maximum.accumulate(side, axis=0) * first).max(0),
        every=side.max(0),
        binary=through[:, :, [0, 2]],
        outgoing=through[:, :, :2],
        incoming=through[:, :, 2:],
        bare=before(bare),
    )
    for key, val in variants.items():
        forms[key] = (np.c_[gate, val.max(1)], np.concatenate([local, val], axis=2))
    probes = rival_probe(b, ally, live, bear, local, variants)
    b.update(
        side=through,
        paired=through.any((1, 2)),
        delay=np.where(live.any(0), np.array(HORIZONS)[live.argmax(0)], 999),
        present=live.any((0, 2)),
        allies=ally.any(1),
    )
    print(
        "paired", b["paired"].sum(), "both directions", np.sum((through[:, :, 0] * through[:, :, 2]).any(1)), flush=True
    )
    return forms, probes


def fit(b, forms, probes, cv, wide):
    n = len(b["r"])
    truth = b["truth"]
    hit = b["hit"]
    enemy = b["enemy"]
    branch = np.zeros((n, 11, 2))
    direct = np.zeros((n, 2))
    for tr, te in zip(*cv, strict=True):
        branch[te] = f.prices(b, b["forms"]["resources"], tr, te)["source"]
    forecasts = {}
    races = {}
    for key, (z, w) in forms.items():
        if not wide and key not in ("base", "through", "binary", "other", "together"):
            continue
        assigned = np.zeros_like(truth)
        gate = np.zeros(n)
        q = probes[key]
        race = np.full_like(b["race"], np.nan)
        for tr, te in zip(*cv, strict=True):
            test = te & enemy.any(1)
            train = tr & hit
            if key == "reassign":
                gate = 1 - forecasts["through"][1][:, 0]
            else:
                x, std = m.transform(z, tr)
                gate[test] = m.expit(std(z[test]) @ m.logistic(x, hit[tr], penalty=120))
                if key == "through":
                    coef = np.column_stack([m.logistic(x, v, penalty=120) for v in b["y"][tr, 3:5].T])
                    direct[te] = m.expit(std(z[te]) @ coef)
            model = choice(w[train], truth[train], enemy[train], 10)
            assigned[test] = model(w[test], enemy[test])
            train = tr & b["probe"]
            test = te & b["probe"]
            if test.any():
                x, std = m.transform(q, train)
                coef = np.column_stack([m.logistic(x, v, penalty=80) for v in b["race"][train].T])
                race[test] = m.expit(std(q[test]) @ coef)
        np.testing.assert_allclose(assigned.sum(1), enemy.any(1), atol=1e-7)
        assert not np.any(assigned[~enemy]) and np.all(gate[enemy.any(1)] > 0)
        joint = np.c_[1 - gate, assigned * gate[:, None]]
        np.testing.assert_allclose(joint.sum(1), 1)
        assert np.isfinite(race[b["probe"]]).all()
        races[key] = race
        forecasts[key] = (assigned, joint, (joint[:, :, None] * branch).sum(1))
        print(key, round(float(((joint - np.c_[~hit, truth]) ** 2).sum(1).mean()), 7), flush=True)
    return forecasts, direct, races


def examples(b, forecasts):
    ids = np.arange(len(b["r"]))
    v = b["priority"]
    relevant = b["probe"] & b["side"][ids, v].any(1)
    ref = forecasts["base"][1][ids, v + 1]
    pr = forecasts["through"][1][ids, v + 1]
    for tag, mask in (("other_first", b["race"][:, 0] > 0), ("shooter_first", b["truth"][ids, v] > 0)):
        q = np.flatnonzero(relevant & mask)
        if not len(q):
            continue
        i = q[np.argmax((ref - pr)[q])]
        row = b["frame"].iloc[i]
        print(
            "replay",
            tag,
            row.series,
            row.demo,
            row["round"],
            b["t"][i],
            g.slot(b["actor"][i]),
            g.slot(v[i]),
            "pressure",
            b["side"][i, v[i]],
            "horizon",
            b["delay"][i, v[i]],
            "risk",
            ref[i],
            pr[i],
            "actor and teammate lags",
            b["race_lags"][i],
            "events",
            b["events"][i],
            "won",
            bool(b["y"][i, 4]),
            flush=True,
        )


def alarms(rows, b, name, v):
    q = v[:, 1:]
    ids = np.arange(len(q))
    who = q.argmax(1)
    pr = q.max(1)
    y = b["truth"][ids, who]
    for cut in (0.25, 0.5):
        idx = e.first_crossing(b, pr, cut)
        if not len(idx):
            continue
        ok = y[idx] > 0
        wrong = b["hit"][idx] & ~ok
        missing = ~b["hit"][idx]
        rows.append(
            dict(
                panel="alarm",
                split="strict",
                scope="all",
                design=name,
                endpoint="source",
                n=len(idx),
                threshold=cut,
                one=pr[idx].mean(),
                two=y[idx].mean(),
                hits=ok.sum(),
                wrong=wrong.sum(),
                no_hit=missing.sum(),
                rounds=len(np.unique(b["r"])),
                median_s=np.median(b["events"][idx[ok], 1]) / 64 if ok.any() else np.nan,
            )
        )


def report(rows, b, split, forecasts, direct, races):
    hit = b["hit"]
    truth = b["truth"]
    target = np.c_[~hit, truth]
    ids = np.arange(len(hit))
    loss = {}
    conditional = {}
    effects = {"direct": (direct - b["y"][:, 3:5]) ** 2}
    probe = {key: (v - b["race"]) ** 2 for key, v in races.items()}
    gate = 1 - forecasts["through"][1][:, 0]
    for name, (v, joint, value) in forecasts.items():
        top = truth[ids, v.argmax(1)]
        conditional[name] = np.c_[((v - truth) ** 2).sum(1), 1 - top]
        shared = np.c_[1 - gate, gate[:, None] * v]
        loss[name] = np.c_[
            ((joint - target) ** 2).sum(1), (joint[:, 0] - target[:, 0]) ** 2, ((shared - target) ** 2).sum(1)
        ]
        effects[name] = (value - b["y"][:, 3:5]) ** 2
        if split != "strict" or name not in ("base", "through", "other", "together", "outgoing", "incoming"):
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
        alarms(rows, b, name, joint)
    if split == "strict":
        examples(b, forecasts)
    scopes = dict(all=ids, first=e.first(b, ids), paired=np.flatnonzero(b["paired"]))
    if split == "strict":
        scopes.update(
            multi=np.flatnonzero(b["multi"]),
            probe=np.flatnonzero(b["probe"]),
            unpaired=np.flatnonzero(b["probe"] & ~b["paired"]),
        )
    for scope, idx in scopes.items():
        arms = [(name, "through") for name in forecasts if name != "through"]
        p.score(rows, b, split, scope, idx, arms, loss, ["joint", "gate", "shared"], "damage")
        p.score(rows, b, split, scope, idx[hit[idx]], arms, conditional, ["brier", "error"], "conditional")
        p.score(rows, b, split, scope, idx, arms + [("direct", "through")], effects, ["death", "win"], "consequence")
        if scope in ("all", "first", "multi", "paired"):
            q = idx[b["probe"][idx]]
            p.score(rows, b, split, scope, q, arms, probe, ["ally_first", "actor_first", "rival_hits"], "race")
        if split == "strict":
            q = idx[b["probe"][idx]]
            rows.append(
                dict(
                    panel="cohort",
                    scope=scope,
                    split=split,
                    design="observed",
                    endpoint="damage",
                    n=len(idx),
                    hits=hit[idx].sum(),
                    duels=len(q),
                    side_first=b["race"][q, 0].sum(),
                    actor_first=b["race"][q, 1].sum(),
                    rival_hits=b["race"][q, 2].sum(),
                    death=b["y"][idx, 3].sum(),
                    wins=b["y"][idx, 4].sum(),
                )
            )


def main():
    d = development()[0]
    b = p.sample(d)
    forms, probes = designs(b)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        bank = fit(b, forms, probes, cv, split == "strict")
        report(rows, b, split, *bank)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "seranditecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
