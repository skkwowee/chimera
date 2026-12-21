"""Timely counter-cover after a fresh injury, development demos only.

At impact A shoots V. Keep a living attacker with a surviving teammate
and select H, V's best positioned live helper within 1600 units of A,
from the current state as in reefhelp16. H is fixed for all controls.
A counter is firearm damage by any of A's living allies J against H
before H damages A and before A dies, by tick +128 inclusive. Original
attacker fire on H is allowed. Half and late require the first such hit
at >=32 and >=64 ticks, respectively. Earlier hits, tied races, short
rounds without the target event and no contact all count against timely alerts. The task predicts
opportunity from the full replay, without evidence players saw or heard
anything. Outcomes are not causal. Injury windows can overlap.

Fit strictly excluding test teams, event and map. The factorized score
predicts probability of remaining unresolved until the warning horizon
times conditional success given no earlier resolution. Only training
rows are filtered for conditional heads. All held rows are predicted.
Report fixed-score series bootstrap intervals, one vote per injury,
and first crossing per eligible round. Stable ties use victim slot order.
The unknown subset has no current J-to-H eye/head or eye/chest line
after static smoke and flash estimates. Potential requires unknown
plus a projected line on direct velocity at .25, .50 or .875 seconds.
Projected J and H motion uses only the last eight ticks. For calls
made on a filtered subset, apply the filter before the first crossing.
A nominated J maximizes present aim proximity times range and readiness,
irrespective of obstructions. Nearest uses distance alone. Tied earliest
counters score against both identities, but still count for occurrence.
Independent binary heads for different horizons need not be monotone.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from exactbridge16 import partners
from focalcover16 import estimate
from gapfresh16 import rotate
from history16 import OUT, development
from leanwarn16 import first
from reefhelp16 import choose, design, norm, outcomes, project
from refugegrid16 import read
from rippleaway16 import sight
from scipy.optimize import minimize
from scipy.special import expit


def sample(d):
    z = read()
    w = {k: p for p, k in enumerate(z["off"])}
    # Repeat -16 in the missing -24 slot. The duplicate flash-duration
    # test at 24 ticks is redundant with the looser 16-tick cutoff.
    x = z["x"][:, [w[i] for i in [-64, -32, -16, -16, -8, 0]]]
    live = x[:, -1, :, 5] > 0
    q = np.arange(len(live))
    a = z["i"]
    v = z["j"]
    ours = np.arange(10) // 5 == v[:, None] // 5
    guards = live & ~ours & (np.arange(10) != a[:, None])
    dist = norm(x[:, -1, :, :3] - x[q, -1, a, None, :3])
    helpers = live & ours & (np.arange(10) != v[:, None]) & (dist <= 1600)
    active = live[q, a] & helpers.any(1) & guards.any(1)
    active &= ~(live[:, None, :] & (x[:, :, :, 5] <= 0)).any((1, 2))
    active &= z["x"][q, w[-1], v, 5] > 0
    result = {key: z[key][active] for key in ("r", "tick", "i", "j", "dmg", "start", "remaining")}
    result["mark"] = z["x"][q, w[-1], v, :3][active]
    assert (result["tick"] >= result["start"] + 64).all()
    result.update(x=x[active], live=live[active], ours=ours[active], guard=guards[active], helper=helpers[active])
    result.update(sight(d, result))
    return result


def approach(z, k, forms, ray, proximity, align, ready, past):
    """How does the helper's route to the attacker intersect covering aim?"""
    x = z["x"]
    u = np.arange(len(k))
    a = z["i"]
    guard = z["guard"]
    loc = x[:, -1, :, :3]
    speed = (loc - x[:, -2, :, :3]) * 8
    prior = np.exp(-degrees(x[:, 1]) / 18)

    def unit(t):
        return t / norm(t)[..., None].clip(min=1)

    def cosine(l, r):
        return (unit(l) * unit(r)).sum(-1)

    def block(slot, sign):
        h = loc[u, slot, None]
        attacker = loc[u, a, None]
        dist = norm(h - loc)
        between = cosine(attacker - h, loc - h)
        width = (1 - between) / 2
        close = np.exp(-dist / 1000)
        watch = align[u, :, slot]
        possible = ray[u, :, slot]
        old = prior[u, :, slot]
        angle = align[u, slot, a, None]
        target = align[u, slot, :]
        pressure = watch * close
        motion = speed * sign
        delta = motion[u, slot, None] - motion
        closing = (unit(loc - h) * delta).sum(-1) / 250
        commit = (unit(attacker - h) * motion[u, slot, None]).sum(-1) / 250
        toward = (unit(h - loc) * motion).sum(-1) / 250
        side = norm(delta) / 250 - abs(closing)
        gain = watch - old
        risk = pressure * (0.3 + 0.7 * ready)
        moving = norm(motion[u, slot]) / 250
        step = past["step"]
        shot = past["shot"][:, :, 1]
        cue = shot * close + step * (dist < 1100) * close
        # One-second event indicators and present separation only.
        # This is not event-time range or an audibility flag.
        peaks = [
            width * pressure,
            angle * pressure,
            pressure * (1 - target),
            risk * possible * width,
            close * closing,
            pressure * closing,
            watch * side,
            pressure * toward,
            pressure * commit,
            pressure * (~possible) * closing,
            pressure * (~possible) * side,
            close * gain,
            close * gain * angle,
            close * watch * align[u, :, a],
            cue * gain,
            cue * closing,
            pressure * step[u, slot, None],
            pressure * shot[u, slot, None],
            pressure * align[u, :, z["j"]],
            pressure * proximity[u, :, a],
        ]
        return np.column_stack([moving, commit[:, 0]] + [np.where(guard, p, -np.inf).max(1) for p in peaks])

    peer = rotate(z["helper"])[u, k]
    for name, slot, sign in [("joint", k, 1), ("other", peer, 1), ("back", k, -1)]:
        forms[name] = np.c_[forms["forward"], block(slot, sign)]
    return forms


def resolved(d, r, forms, y, stop):
    """Resolution labels are only used in the legal training fold."""

    def fit(x, use, t, b):
        a = x[use]
        mu = a.mean(0)
        sd = a.std(0).clip(min=0.05)
        z = (a - mu) / sd
        t = t[use].astype(float)
        p = t.mean()
        assert 0 < p < 1

        def obj(v):
            pred = z @ v[1:] + v[0]
            g = expit(pred) - t
            return (np.logaddexp(0, pred).sum() - pred @ t + 45 * (v[1:] @ v[1:]), np.r_[g.sum(), z.T @ g + 90 * v[1:]])

        init = np.r_[np.log(p / (1 - p)), np.zeros(z.shape[1])]
        res = minimize(obj, init, jac=True, method="L-BFGS-B", options=dict(maxiter=130, ftol=1e-10))
        assert res.success and abs(res.jac).max() < 0.10, (res.message, abs(res.jac).max())
        return expit((x[b] - mu) / sd @ res.x[1:] + res.x[0])

    result = {}
    for f in ("forward", "sweep"):
        x = forms[f]
        result["gate_" + f] = {}
        for ticks, name in [(32, "half"), (64, "late")]:
            p = np.full(len(r), np.nan)
            still = stop >= ticks
            assert not (y[name] & ~still).any()
            for a, b in partners(d, r, 0, "both", True):
                survive = fit(x, a, still, b)
                conditional = fit(x, a & still, y[name], b)
                p[b] = survive * conditional
            assert np.isfinite(p).all()
            result["gate_" + f][name] = p
            print(f, name, ((p - y[name]) ** 2).mean(), flush=True)
    return result


def reach(d, z, k, forms, ray, proximity, align, ready, blind, screen):
    """Sweep 8 radial paths of H and J separately under fixed smoke.

    Test 90- and 225-unit offsets along passable eye segments. Other
    actors stay still. Geometry is a possible opening, not navigability.
    Weighted sweeps emphasize the current direction of travel. Mirror
    uses identical rays with direction weights reversed.
    """
    from pathlib import Path

    from sight16 import TriangleMesh, clear, rtcore_scene
    from startcover16 import clouds, obscured

    u = np.arange(len(k))
    a = z["i"]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    frame["seconds"] = (z["tick"] - z["start"]) / 64
    bank = clouds(frame)
    x = z["x"][:, -1]
    velocity = (x[:, :, :3] - z["x"][:, -2, :, :3]) * 8
    guard = z["guard"]
    live_ray = ray[u, :, k] & guard
    probes = np.zeros((len(k), 10, 2, 2, 3), "f")
    for name, idx in frame.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        i, j = np.where(guard[idx])
        q = idx[i]

        def eye(pos):
            p = pos[:, :3].copy()
            p[:, 2] += 64 - 18 * pos[:, 11]
            return p

        g = eye(x[q, j])
        h = eye(x[q, k[q]])
        body = h.copy()
        body[:, 2] -= 19 - 4 * x[q, k[q], 11]
        for m, (slot, p) in enumerate(((k[q], h), (j, g))):
            for angle in np.arange(8) * np.pi / 4:
                unit = np.array([np.cos(angle), np.sin(angle), 0], "f")
                intent = (velocity[q, slot] @ unit / 240).clip(-1, 1)
                for step, dist in enumerate((90, 225)):
                    offset = unit * dist
                    from_eye = g + m * offset
                    to_body = body + (1 - m) * offset
                    possible = clear(scene, p, p + offset) & clear(scene, from_eye, to_body)
                    possible &= ~obscured(bank, q, from_eye, to_body) & ~blind[q, j]
                    probes[q, j, m, step] += (
                        possible[:, None] * np.column_stack([np.ones(len(q)), (1 + intent) ** 2, (1 - intent) ** 2]) / 8
                    )
        del mesh, scene, tri
    close = proximity[u, :, k]
    angle = align[u, :, k]
    on = live_ray
    bearing = close * (0.15 + angle) * (0.25 + 0.75 * ready) * guard
    near = close * guard
    score = on * bearing
    base = np.c_[
        z["live"][u, z["j"]],
        z["helper"].sum(1),
        guard.sum(1),
        z["i"] < 5,
        align[u, k, a],
        align[u, a, k],
        ray[u, k, a],
        ray[u, a, k],
        proximity[u, k, a],
        near.max(1),
        near.sum(1),
        bearing.max(1),
        bearing.sum(1),
        score.max(1),
        score.sum(1),
        on.any(1),
        norm(velocity[u, k]) / 250,
        z["dmg"],
        forms["forward"][:, -8:],
    ]
    for idx, model in enumerate(("radial", "sweep", "mirror")):
        reach = probes[:, :, :, :, idx]
        factors = []
        for m in range(2):
            for step in range(2):
                rate = reach[:, :, m, step]
                threat = rate * bearing
                factors.extend(
                    [(rate * guard).max(1), threat.max(1), threat.sum(1), (threat * ~on).max(1), (rate * near).max(1)]
                )
        forms[model] = np.c_[base, np.column_stack(factors)]
    forms["compact"] = base
    return forms


def report(d, z, pred, labels, masks, interception, identity):
    r = z["r"]
    tick = z["tick"]
    frame = d.iloc[r].reset_index(drop=True)
    rows = []
    all_rounds = len(np.unique(r))
    for scope in ("all", "first", "quiet", "unknown", "watched", "potential", "repeat", "multiple"):
        use = masks[scope]
        n = use.sum()
        w = np.full(n, 1 / n)
        df = frame[use]
        rows.append(
            dict(
                section="counts",
                scope=scope,
                n=n,
                rounds=len(np.unique(r[use])),
                series=df.series.nunique(),
                **{key: y[use].sum() for key, y in labels.items()},
            )
        )
        for key, y in labels.items():
            tests = [
                ("direct", "forward"),
                ("field", "forward"),
                ("linked", "forward"),
                ("reverse", "forward"),
                ("wrong", "linked"),
                ("stale", "linked"),
                ("rotate", "linked"),
                ("forward", "joint"),
                ("other", "joint"),
                ("back", "joint"),
                ("field", "compact"),
                ("forward", "compact"),
                ("compact", "radial"),
                ("radial", "sweep"),
                ("mirror", "sweep"),
                ("forward", "sweep"),
                ("field", "sweep"),
            ]
            if key != "counter":
                tests.extend(
                    [
                        ("forward", "gate_forward"),
                        ("sweep", "gate_sweep"),
                        ("direct", "gate_sweep"),
                        ("field", "gate_sweep"),
                    ]
                )
            for ref, model in tests:
                if scope != "all" and ref not in ("field", "forward"):
                    continue
                p = pred[model][key][use]
                b = pred[ref][key][use]
                target = y[use]
                delta = (b - target) ** 2 - (p - target) ** 2
                ci = compare(df, delta, w)
                rows.append(
                    dict(
                        section="score",
                        scope=scope,
                        outcome=key,
                        n=n,
                        ref=ref,
                        model=model,
                        observed=target.mean(),
                        forecast=p.mean(),
                        base=((b - target) ** 2).mean(),
                        brier=((p - target) ** 2).mean(),
                        gain=delta.mean(),
                        **ci,
                    )
                )
    for name in ("counter", "half", "late"):
        for model in ("direct", "linked", "forward", "joint", "gate_forward", "gate_sweep", "compact", "sweep"):
            if name not in pred[model]:
                continue
            p = pred[model][name]
            for cut in dict(counter=(0.2, 0.35, 0.5), half=(0.08, 0.12, 0.16, 0.20), late=(0.04, 0.06, 0.08, 0.10))[
                name
            ]:
                for scope in ("all", "potential", "unknown") if model == "forward" else ("all",):
                    idx = first((p >= cut) & masks[scope], r, tick)
                    if len(idx) < 12:
                        continue
                    n = len(idx)
                    success = labels[name][idx]
                    counter = labels["counter"][idx]
                    lag = interception[idx][success]
                    ci = compare(frame.iloc[idx], success - p[idx], np.full(n, 1 / n))
                    rows.append(
                        dict(
                            section="alarm",
                            scope=scope,
                            outcome=name,
                            model=model,
                            threshold=cut,
                            n=n,
                            coverage=n / all_rounds,
                            forecast=p[idx].mean(),
                            observed=success.mean(),
                            correct=success.sum(),
                            early=(counter & ~success).sum(),
                            missed=(~counter).sum(),
                            median_ticks=np.median(lag) if len(lag) else None,
                            bias_low=ci["series_low"],
                            bias_high=ci["series_high"],
                            named=((z["named"][idx] == identity[idx]) & success).sum(),
                            nearest=((z["nearest"][idx] == identity[idx]) & success).sum(),
                            **{k: t[idx].sum() for k, t in labels.items()},
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "inlethelp.csv", index=False, float_format="%.9f")
    print(
        table.loc[
            (table.scope == "all") & table.ref.isin(["field", "forward"]),
            ["outcome", "ref", "model", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


def main():
    d = development()[0]
    z = sample(d)
    k = choose(z)
    z["chosen"] = k
    r = z["r"]
    truth, extra, masks, past, hits, kill, interception, ta, tv, tk, attack = outcomes(d, z, k)
    stop = np.minimum.reduce([ta, tk, attack, interception])
    labels = dict(counter=truth["counter"], half=truth["counter"] & (interception >= 32), late=extra["late"])
    forms, aligned, *geom = design(d, z, k, masks, past)
    masks["first"] = np.zeros(len(k), bool)
    masks["first"][first(k >= 0, r, z["tick"])] = True
    forms = project(d, z, k, forms, masks, *geom)
    for name in ("dry", "nearby"):
        del forms[name]
    forms = approach(z, k, forms, *geom[:4], past)
    forms = reach(d, z, k, forms, *geom)
    u = np.arange(len(k))
    _, proximity, align, ready, *_ = geom
    near = proximity[u, :, k]
    bearing = near * (0.1 + align[u, :, k]) * (0.25 + 0.75 * ready)
    z["named"] = np.where(z["guard"], bearing, -1).argmax(1)
    z["nearest"] = np.where(z["guard"], near, -1).argmax(1)
    tied = z["guard"] & (hits == interception[:, None])
    identity = np.where((tied.sum(1) == 1) & truth["counter"], tied.argmax(1), -1)
    pred = estimate(d, r, forms, labels)
    pred.update(resolved(d, r, forms, labels, stop))
    np.savez_compressed(
        OUT / "inlethelp-local.npz",
        **{key: z[key] for key in ("r", "tick", "i", "j", "chosen", "guard", "start", "named", "nearest")},
        **{key: pred[key]["counter"] for key in ("direct", "field", "linked", "forward", "joint", "compact", "sweep")},
        **{model + "_" + outcome: pred[model][outcome] for model in pred for outcome in ("half", "late")},
        **truth,
        half=labels["half"],
        late=labels["late"],
        p_half=pred["forward"]["half"],
        p_late=pred["forward"]["late"],
        potential=masks["potential"],
        unknown=masks["unknown"],
        hit=hits,
        aligned=aligned,
        interception=interception,
        attack=attack,
        ta=ta,
        tv=tv,
        tk=tk,
        kill=kill,
    )
    report(d, z, pred, labels, masks, interception, identity)


if __name__ == "__main__":
    main()
