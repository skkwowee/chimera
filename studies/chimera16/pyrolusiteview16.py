"""Pyrolusite. Which quiet teammate is approaching the shooter's line?

Development-only replication on Columbite's same footage. All eligible
responders have no estimated opponent on their screen at the reading
or 250 ms earlier. Preplant wound clocks at 0, 1 or 2 seconds are chosen
by the spectator. Responders are alive, silent for half a second and
within 750 units of a living teammate who fired within the last 16 ticks.
Use the nearest such shooter. No enemy position or identity is supplied
to forecasts. The main fit uses only friendly data, public counts,
static walls and current smoke. The separate Audio fit adds anonymous
reports and screens. Hearing, awareness and communication are unknown.

Primary comparison of one-second firing rates for quiet teammates
matched on exact shooter and clock but differing in Forward. Draw
eight points 96 to 1,800 units along the shooter's present gaze.
A point must be clear for the shooter, blocked for the responder,
then clear from the responder's projected position. Move horizontally
at the past quarter second's speed and heading for another half second.
Clamp travel to 128 units, stopping before walls. Forward marks any
newly shared point, regardless of where a responder faces. This
estimates a possible opening. It does not imply a target or actual entry.
Realized instead tests any newly shared point from the actual position
at 0.5 s under the same frozen map, smoke and gaze. Ineligible future
poses, including death and round end by then, count as no realization.
Same_point means at least one projected new point became reachable.
Neither future pose nor outcomes inform cohort or predictors.

Average entering minus other teammates within mixed groups and give
groups equal weight. A group has one shooter and one tick within a
round. The same player may qualify repeatedly. Adjusted regresses
these paired differences on group differences in HP, gear, readiness,
weapons, stance and heading, relative position, speed, motion, route
and static coverage. Report the intercept, with 2,000 resamples of
whole series refitting slopes. Slopes have a 0.001 ridge for numerical
stability after scaling. Adjusted_placebos adds differences in all
control flags. Earlier uses the actor's previous quarter-second move
ending 250 ms ago, Back reverses motion, Borrow_move rotates movement
among candidates of the same shooter at own speed, Prior uses the
shooter's 0.5 s old aim and Borrow substitutes another teammate's aim
if possible. Each exposure matches its own groups. Residual subtracts
held predictions before averaging. Raw and residual intervals use
5,000 whole-series draws with forecasts fixed. These are conditional
associations. Within a group the round winner is constant.

First in paired rows uses the first mixed clock per round. Caliper
requires both ready, same weapon family, distance to shooter within
240 units of each other, separation at most 450, quarter-second travel
within 28 units and HP within 45. Moving requires both moved at least
12 units. Open requires an estimated screen for the shooter, Quiet
excludes it, Silent also excludes responder audio, Blocked excludes
any currently shared point. Late excludes impact clocks.

Safe requires firing within 1 s and surviving through 2 s. Damage
requires replying then dealing gun HP by 2 s. Trade requires killing
the shooter's gun killer strictly later within 96 ticks and 2 s
overall. Safe_trade adds survival. Survive ignores firing. After
means firing first at ticks 33 to 64. Late_after also requires
Realized. Earlier round ends truncate observation. These are labels
for review and need not describe coordinated shots.

Fit Tantalite logistic models with 20 accelerated steps. Base includes
static coverage and friendly movement. Forward and its controls each
add one flag. Rays adds eight projected coverage features instead.
Score binary Brier on all eligible players, or on the first eligible
clock per round for First. Strict excludes teams, event and map.
Teams permits map. Maps excludes map alone. Calls keep first crossing
per round, then highest probability and earliest row. Lead measures
median seconds on hits. Examples use 35% fire calls among matched
entrants and print tick offsets at 64 Hz. All refinements, additional
outcomes and cuts are exploratory. Offline replay only.
"""

import time

import numpy as np
import pandas as pd
from columbiteview16 import (
    OUT,
    Path,
    TriangleMesh,
    bootstrap,
    clear,
    clouds,
    cohort,
    dot,
    eye,
    first,
    folds,
    inputs,
    load,
    logits,
    norm,
    obscured,
    ray,
    read,
    rtcore_scene,
    targets,
    unit,
    wrap,
)

FILE = OUT / "pyrolusiteview.csv"


def added(d, t, z, b):
    """Project current and earlier horizontal movement. Future rows supply outcomes only."""
    u, i, j = t["u"], t["i"], t["j"]
    f = d.iloc[t["r"]].reset_index(drop=True)
    f["seconds"] = z["sec"][u]
    cloud = clouds(f)
    at, prev, past = [eye(z["x"][u, q, i].astype(float)) for q in range(3)]
    origin = eye(z["x"][u, 0, j]).astype(float)
    direction = ray(z["x"][u, 0, j])
    offset = t["age"] + 32
    col = np.searchsorted(b["off"], offset)
    np.testing.assert_array_equal(b["off"][col], offset)
    future = b["x"][z["ix"][u], col, i]
    active = (future[:, 5] > 0) & (t["loss"] > 32) & (b["remaining"][z["ix"][u]] > offset)
    where = eye(future.astype(float))
    where[~active] = at[~active]
    distances = np.array([96, 192, 320, 480, 640, 896, 1280, 1800])
    n = len(u)
    projected = {
        k: np.zeros((n, len(distances)), bool) for k in ("forward", "earlier", "back", "actual", "borrow_move")
    }
    # Borrow direction from the next quiet teammate of this shooter, keep own speed.
    own = at - prev
    own[:, 2] = 0
    bins = 10 * t["u"] + j
    order = np.argsort(bins, kind="stable")
    index = np.arange(n)
    starts = np.unique(bins[order], return_index=True)[1]
    ends = np.r_[starts[1:], n]
    index[order] = np.roll(order, -1)
    index[order[ends - 1]] = order[starts]
    np.testing.assert_array_equal(bins[index], bins)
    move = unit(own[index]) * norm(own)[:, None]
    for name, ix in f.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        points = origin[ix, None] + direction[ix, None] * distances[None, :, None]
        ends = points.reshape(-1, 3)
        idx = np.repeat(ix, len(distances))

        def reachable(pos, scene=scene, ends=ends, idx=idx):
            begin = np.repeat(pos, len(distances), axis=0)
            valid = clear(scene, begin, ends) & ~obscured(cloud, idx, begin, ends)
            return valid.reshape(len(pos), -1)

        a = at[ix]
        new = reachable(origin[ix]) & ~reachable(a)
        for what, velocity in (
            ("forward", own[ix]),
            ("earlier", prev[ix] - past[ix]),
            ("back", -own[ix]),
            ("borrow_move", move[ix]),
        ):
            delta = 2 * velocity
            delta[:, 2] = 0
            delta *= 128 / norm(delta).clip(128)[:, None]
            wall = scene.run(
                np.ascontiguousarray(a, dtype="f"), np.ascontiguousarray(delta, dtype="f"), query="DISTANCE"
            )
            scale = np.where(norm(delta) > 0, (wall - 12 / norm(delta).clip(1)).clip(0, 1), 0)
            projected[what][ix] = new & reachable(a + delta * scale[:, None])
        projected["actual"][ix] = new & reachable(where[ix])
        del mesh, scene, tri
    np.testing.assert_array_equal(projected["forward"].any(1), t["enter"])
    return projected


def prepare():
    ds = load()
    z = read()
    d = ds[0]
    t = cohort(z)
    y = targets(ds, t)
    forms = inputs(ds, z, t)
    hidden = ~t["view"]
    t = {k: a[hidden] for k, a in t.items()}
    y = {k: a[hidden] for k, a in y.items()}
    forms = {k: a[hidden] for k, a in forms.items()}
    u, i, j = t["u"], t["i"], t["j"]
    steps = added(d, t, z, ds[2])
    actual = steps.pop("actual")
    y = dict(
        fire=y["fire"],
        damage=y["damage"],
        trade=y["trade"],
        safe=y["safe"],
        survive=~y["loss"],
        safe_trade=y["trade"] & ~y["loss"],
        realized=actual.any(1),
        after=(t["action"] > 32) & y["fire"],
        stopped=y["stopped"],
        late_after=actual.any(1) & (t["action"] > 32) & y["fire"],
    )
    t["same_point"] = (actual & steps["forward"]).any(1)
    variants = {k: v.any(1) for k, v in steps.items()}
    for name in ("prior", "borrow"):
        variants[name] = forms[name][:, -2] > 0
    np.testing.assert_array_equal(variants["back"], forms["back"][:, -2] > 0)
    now = z["x"][u, 0, i].astype(float)
    past = z["x"][u, 1, i].astype(float)
    last = z["x"][u, 2, i].astype(float)
    shooter = z["x"][u, 0, j].astype(float)
    pos = eye(now)
    face = ray(now)
    aim = ray(shooter)
    diff = pos - eye(shooter)
    radius = norm(diff)
    move = pos - eye(past)
    old = eye(past) - eye(last)
    move[:, 2] = 0
    old[:, 2] = 0
    speed = norm(move)
    align = dot(unit(diff), aim)
    front = dot(aim, diff)
    offset = diff - aim * front[:, None]
    turn = abs(wrap(now[:, 3] - past[:, 3]))
    kit = z["kit"][u, i]
    gun = kit[:, 12]
    ready = (gun >= 4) & (now[:, 8] > 0) & (now[:, 9] == 0) & (now[:, 14] <= 0)
    t.update(pos=pos, ready=ready, speed=speed, hp=now[:, 5], weapon=gun, aim=align)
    # In Columbite, the first 56 columns are the friendly state plus public counts.
    # The last ten Static columns describe current visibility to fixed map points.
    active = forms["basic"]
    fixed = forms["static"][:, -10:]
    assert active.shape[1] == 80
    np.testing.assert_array_equal(active, forms["static"][:, :-10])
    extra = np.c_[
        ready,
        gun == 6,
        gun == 1,
        gun == 2,
        kit[:, 11],
        radius / 750,
        align,
        front / 750,
        norm(offset) / 750,
        turn / 90,
        dot(face, unit(offset)),
        speed / 64,
        norm(old) / 64,
        dot(move, aim) / 64,
        dot(move, unit(diff)) / 64,
        dot(move, face) / 64,
        dot(unit(move), unit(old)),
        norm(move - old) / 64,
    ]
    base = np.c_[active[:, :56], fixed, extra]
    # Alternate models that project a different motion put a single indicator on the same baseline.
    designs = dict(base=base, audio=np.c_[base, active[:, 56:]], rays=np.c_[base, forms["full"][:, -8:]])
    for k, v in variants.items():
        designs[k] = np.c_[base, v]
    # Small matched linear adjustment. Avoid constants e.g., shooter, clock and team.
    controls = np.c_[
        ready,
        gun == 5,
        gun == 4,
        kit[:, 11],
        now[:, 5] / 100,
        now[:, 6] / 100,
        now[:, 7] / 5000,
        now[:, 14] > 0,
        now[:, 9] > 0,
        now[:, 10] > 0,
        z["kit"][u, i, 0],
        now[:, 5] < last[:, 5],
        radius / 750,
        (radius / 750) ** 2,
        diff[:, 2] / 100,
        align,
        front / 750,
        norm(offset) / 750,
        dot(face, aim),
        dot(face, unit(diff)),
        turn / 90,
        np.exp(-z["dist"][u, 0, :, i].min(1) / 750),
        speed / 64,
        norm(old) / 64,
        dot(move, face) / 64,
        dot(move, aim) / 64,
        dot(move, unit(diff)) / 64,
        dot(unit(move), unit(old)),
        fixed[:, 0],
        fixed[:, 3:],
    ]
    assert len(u) == 26324 and np.isfinite(controls).all()
    print("eligibility", len(u), {k: int(v.sum()) for k, v in variants.items()})
    return d, t, y, designs, controls, variants


def pairs(t):
    """Every unordered pair of quiet teammates at the exact same shooter clock."""
    key = 10 * t["u"] + t["j"]
    a = np.argsort(key, kind="stable")
    _, g, n = np.unique(key[a], return_inverse=True, return_counts=True)
    assert n.max() <= 4
    slots = np.full((len(n), 4), -1)
    slots[g, np.arange(len(g)) - (n.cumsum() - n)[g]] = a
    i, j = np.triu_indices(4, 1)
    h, m = (slots[:, k].ravel() for k in (i, j))
    h, m = h[m >= 0], m[m >= 0]
    assert np.array_equal(key[h], key[m]) and (t["i"][h] != t["i"][m]).all()
    return h, m


def select(t, candidates, entered, scope):
    a, b = candidates
    keep = entered[a] != entered[b]
    h = np.where(entered[a], a, b)[keep]
    m = np.where(entered[a], b, a)[keep]
    r = t["r"][h]
    shot = 10 * t["u"][h] + t["j"][h]

    def gap(name):
        return abs(t[name][h] - t[name][m])

    age = t["age"][h]
    side = t["side"][h]
    peer = t["peer_view"][h]
    assert (peer == t["peer_view"][m]).all()
    if scope == "first":
        earliest = first(r, t["tick"][h], np.zeros(len(h)), np.ones(len(h), bool))
        ok = np.isin(t["u"][h], t["u"][h][earliest])
    elif scope == "caliper":
        ok = (
            t["ready"][h]
            & t["ready"][m]
            & (gap("dist") <= 240)
            & (gap("speed") <= 28)
            & (gap("hp") <= 45)
            & (t["weapon"][h] == t["weapon"][m])
            & (norm(t["pos"][h] - t["pos"][m]) <= 450)
        )
    elif scope == "moving":
        ok = (t["speed"][h] >= 12) & (t["speed"][m] >= 12)
    elif scope == "silent":
        cue = t["step"] | t["gun"]
        ok = ~peer & ~cue[h] & ~cue[m]
    elif scope == "late":
        ok = age > 0
    elif scope == "ct":
        ok = side == 1
    elif scope == "t":
        ok = side == 0
    elif scope == "open":
        ok = peer
    elif scope == "quiet":
        ok = ~peer
    elif scope == "blocked":
        ok = ~t["shared"][h] & ~t["shared"][m]
    else:
        assert scope == "all"
        ok = r >= 0
    h, m = h[ok], m[ok]
    _, ix, cluster, count = np.unique(shot[ok], return_index=True, return_inverse=True, return_counts=True)

    def mean(v):
        if v.ndim == 1:
            return np.bincount(cluster, v) / count
        out = np.zeros((len(count), v.shape[1]))
        np.add.at(out, cluster, v)
        return out / count[:, None]

    return h, m, mean, r[ok][ix]


def regression(d, r, delta, outcome):
    """Regression of matched differences, refit whenever a series is resampled."""
    valid = delta.std(0) > 1e-6
    x = np.c_[np.ones(len(r)), delta[:, valid] / delta[:, valid].std(0)]
    g = pd.factorize(d.series.iloc[r])[0]
    groups = np.unique(g)
    xx = np.stack([x[g == k].T @ x[g == k] for k in groups])
    xy = np.stack([x[g == k].T @ outcome[g == k] for k in groups])
    reg = np.eye(x.shape[1]) * 0.001
    reg[0, 0] = 0
    boot = np.random.default_rng(16).multinomial(len(groups), np.ones(len(groups)) / len(groups), size=2000)
    w = np.vstack([np.ones(len(groups)), boot])
    gram = (w @ xx.reshape(len(groups), -1)).reshape(len(w), *xx.shape[1:])
    target = (w @ xy.reshape(len(groups), -1)).reshape(len(w), *xy.shape[1:])
    coef = np.linalg.solve(gram + reg, target)[:, 0]
    lo, hi = np.quantile(coef[1:], [0.025, 0.975], axis=0)
    return coef[0], lo, hi


def matched(d, t, y, p, controls, variant, rows):
    cand = pairs(t)
    labels = list(y)
    values = np.column_stack(list(y.values())).astype(float)
    for key, v in variant.items():
        scopes = (
            ("all", "first", "t", "ct", "caliper", "moving", "open", "quiet", "late", "silent", "blocked")
            if key == "forward"
            else ("all",)
        )
        for scope in scopes:
            h, m, avg, r = select(t, cand, v, scope)
            high, low = avg(values[h]), avg(values[m])
            ci = bootstrap(d, r)
            print(
                "matched",
                key,
                scope,
                len(r),
                len(h),
                round(float(high[:, 0].mean()), 5),
                round(float(low[:, 0].mean()), 5),
            )
            if key == "forward" and scope == "all":
                assert len(r) == 1426
                np.testing.assert_allclose([high[:, 0].mean(), low[:, 0].mean()], [0.28553, 0.16012], atol=0.00001)
            common = dict(scope=scope, exposure=key, n=len(r), pairs=len(h))
            for j, label in enumerate(labels):
                delta = high[:, j] - low[:, j]
                rows.append(
                    dict(
                        kind="paired",
                        **common,
                        target=label,
                        model="raw",
                        score=high[:, j].mean(),
                        base=low[:, j].mean(),
                        **ci(delta),
                    )
                )
                if (
                    key == "forward"
                    and scope in ("all", "first", "caliper", "quiet", "open", "late")
                    and label in FORECAST
                ):
                    for model in ("base", "audio"):
                        pred = p["strict"][model][label]
                        a = high[:, j] - avg(pred[h])
                        b = low[:, j] - avg(pred[m])
                        rows.append(
                            dict(
                                kind="paired",
                                **common,
                                target=label,
                                model="residual_" + model,
                                score=a.mean(),
                                base=b.mean(),
                                **ci(a - b),
                            )
                        )
            if scope in ("all", "first", "t", "ct", "caliper", "quiet", "open", "late", "moving"):
                estimate, lo, hi = regression(d, r, avg(controls[h] - controls[m]), high - low)
                for j, label in enumerate(labels):
                    rows.append(
                        dict(
                            kind="paired",
                            **common,
                            target=label,
                            model="adjusted",
                            gain=estimate[j],
                            low=lo[j],
                            high=hi[j],
                            series=d.series.iloc[r].nunique(),
                        )
                    )
            if key == "forward" and scope in ("all", "first", "open", "quiet", "late"):
                # Distinguish corridor geometry or older movements from the current projection.
                controls_plus = np.column_stack([controls, *[v_ for nm, v_ in variant.items() if nm != "forward"]])
                estimate, lo, hi = regression(d, r, avg(controls_plus[h] - controls_plus[m]), high - low)
                for j, label in enumerate(labels):
                    rows.append(
                        dict(
                            kind="paired",
                            **common,
                            target=label,
                            model="adjusted_placebos",
                            gain=estimate[j],
                            low=lo[j],
                            high=hi[j],
                            series=d.series.iloc[r].nunique(),
                        )
                    )
            if key == "forward" and scope in ("all", "first", "caliper"):
                for name in ("hp", "dist", "speed", "ready", "aim", "framed", "shared", "same_point"):
                    a = avg(t[name][h])
                    b = avg(t[name][m])
                    rows.append(
                        dict(
                            kind="balance",
                            **common,
                            target=name,
                            model="raw",
                            score=a.mean(),
                            base=b.mean(),
                            **ci(a - b),
                        )
                    )


FORECAST = ("fire", "damage", "trade", "safe", "survive", "realized", "after")


def predict(d, t, y, x):
    group, panel = folds(d, t["r"])
    start = time.monotonic()
    out = {s: {} for s in panel}
    for mode, data in x.items():
        main = mode in ("base", "forward", "rays")
        names = FORECAST if main or mode == "audio" else ("fire", "realized")
        labels = np.column_stack([y[q] for q in names]).astype(float)
        for s, parts in panel.items():
            if s != "strict" and not main:
                continue
            preds = np.full(labels.shape, np.nan)
            for a, b in parts:
                tr = a[group]
                te = b[group]
                assert not (tr & te).any()
                lhs = data[tr]
                mu = lhs.mean(0)
                sd = lhs.std(0).clip(0.05)
                v = np.c_[np.ones(len(lhs)), ((lhs - mu) / sd).clip(-5, 5)]
                w = np.c_[np.ones(te.sum()), ((data[te] - mu) / sd).clip(-5, 5)]
                beta = logits(v, labels[tr], steps=20)
                preds[te] = 1 / (1 + np.exp(-w @ beta))
            assert np.isfinite(preds).all()
            out[s][mode] = dict(zip(names, preds.T, strict=True))
            print(
                mode,
                s,
                round(time.monotonic() - start, 2),
                round(float(((preds[:, 0] - labels[:, 0]) ** 2).mean()), 7),
                flush=True,
            )
    return out


def evaluate(d, t, y, panel, v, rows):
    r = t["r"]
    all_ = r >= 0
    earliest = first(r, t["tick"], np.zeros(len(r)), all_)
    h, m, _, _ = select(t, pairs(t), v["forward"], "all")
    mixed = np.zeros(len(r), bool)
    mixed[h] = mixed[m] = True
    scopes = dict(
        all=all_,
        first=np.isin(t["u"], t["u"][earliest]),
        mixed=mixed,
        late=t["age"] > 0,
        t=t["side"] == 0,
        ct=t["side"] == 1,
        quiet=~t["peer_view"],
    )
    for name, scope in scopes.items():
        ci = bootstrap(d, r[scope])
        for split, p in panel.items():
            if name not in ("all", "first") and split != "strict":
                continue
            refs = [("forward", "base"), ("rays", "base"), ("rays", "forward")]
            if name in ("all", "first", "mixed") and split == "strict":
                refs.extend([("forward", k) for k in v if k != "forward"])
            for model, ref in refs:
                for label in FORECAST:
                    if label not in p[ref] or label not in p[model]:
                        continue
                    target = y[label][scope]
                    q = p[model][label][scope]
                    left = (q - target) ** 2
                    right = (p[ref][label][scope] - target) ** 2
                    rows.append(
                        dict(
                            kind="brier",
                            scope=name,
                            split=split,
                            target=label,
                            model=model,
                            ref=ref,
                            n=len(target),
                            hits=target.sum(),
                            observed=target.mean(),
                            pred=q.mean(),
                            score=left.mean(),
                            base=right.mean(),
                            **ci(right - left),
                        )
                    )
    q = panel["strict"]["rays"]
    for name, mask in [("all", all_), ("mixed", mixed), ("entry", t["enter"]), ("matched_entry", mixed & t["enter"])]:
        rounds = len(np.unique(r[mask]))
        for label, levels, lag in [
            ("fire", (0.25, 0.35, 0.5, 0.65), t["action"]),
            ("trade", (0.05, 0.1, 0.15), t["revenge"]),
        ]:
            pred = q[label]
            for cutoff in levels:
                idx = first(r, t["tick"], pred, mask & (pred >= cutoff))
                if not len(idx):
                    continue
                hits = idx[y[label][idx]]
                lead = lag[hits] / 64
                rows.append(
                    dict(
                        kind="call",
                        scope=name,
                        split="strict",
                        model="rays",
                        target=label,
                        cut=cutoff,
                        n=len(idx),
                        rounds=rounds,
                        hits=len(hits),
                        miss=len(idx) - len(hits),
                        observed=len(hits) / len(idx),
                        pred=pred[idx].mean(),
                        lead=np.median(lead) if len(lead) else np.nan,
                        half=(lead >= 0.5).sum(),
                        safe=y["safe"][idx].sum(),
                        trade=y["trade"][idx].sum(),
                        damage=y["damage"][idx].sum(),
                    )
                )
    # Replay examples from the first 35% fire forecast on a projected entrant in a mixed group.
    selected = first(r, t["tick"], q["fire"], mixed & t["enter"] & (q["fire"] >= 0.35))
    for side in (0, 1):
        eligible = (t["side"][h] == side) & np.isin(h, selected)
        for code, mask in [
            ("trade", y["safe"][h] & y["trade"][h] & ~y["fire"][m]),
            ("hit", y["safe"][h] & y["damage"][h] & ~y["fire"][m]),
            ("miss", ~y["fire"][h] & y["fire"][m]),
            ("fall", y["stopped"][h] & y["fire"][m]),
        ]:
            opts = np.flatnonzero(eligible & mask)
            if not len(opts):
                continue
            choice = (
                opts[np.argmax(t["action"][h[opts]])]
                if code in ("trade", "hit")
                else opts[np.argmax(q["fire"][h[opts]])]
            )
            a, b = h[choice], m[choice]
            f = d.iloc[r[a]]
            print(
                "example",
                code,
                f.pair,
                f["map"],
                f["round"],
                t["tick"][a],
                "CT" if side else "T",
                "shooter",
                t["j"][a] % 5 + 1,
                "lag",
                t["recent"][a],
                "fall",
                t["peer_loss"][a],
                "screen",
                t["peer_view"][a],
            )
            for k in (a, b):
                print(
                    "responder",
                    t["i"][k] % 5 + 1,
                    round(float(q["fire"][k]), 3),
                    "reach",
                    y["realized"][k],
                    "reply",
                    t["action"][k],
                    "hp",
                    t["deal"][k],
                    "loss",
                    t["loss"][k],
                    "trade",
                    int(t["revenge"][k]) if y["trade"][k] else -1,
                )


def main():
    d, t, y, x, controls, variant = prepare()
    p = predict(d, t, y, x)
    rows = []
    matched(d, t, y, p, controls, variant, rows)
    evaluate(d, t, y, p, variant, rows)
    df = pd.DataFrame(rows)
    assert not df.duplicated(["kind", "scope", "exposure", "model", "target", "split", "ref", "cut"]).any()
    df.to_csv(FILE, index=False, float_format="%.9f")
    print(
        df.query("scope=='all' and exposure=='forward' and model in ('raw','adjusted') and kind=='paired'")[
            ["target", "model", "score", "base", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
