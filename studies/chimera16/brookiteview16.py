"""Brookite. Forecast a fight before either teammate has a screen.

Reuse closest quiet teammate pairs from Tanzanite at +32 ticks.
Development only. At the pause neither has an estimated enemy on
screen. No future filtering or required survival. Primary label is
the first member of the pair to give or take opposing firearm damage
in the next 192 ticks with a full 64 ticks before either member fires
or exchanges gun HP. Ties, earlier actions and ends count as none.
Primary score sums three class Brier across all pairs against the
Tanzanite motion + bearing control. Secondary squared contrast loss
isolates role. Positive gain favors full. Early has no lead restriction.
Firstgun asks who shoots first with same clean lead. Safe requires the
first HP actor deal before taking and survive through the horizon.
Exposed requires taking first and not shooting up to and including
the injury. Duo requires a second teammate exchanging with any enemy
in the next 64 ticks after the first exchange, by the same horizon.

No opposing coordinates in the models apart from anonymous alignment
to estimated reports and estimated friendly-screen flags. Assume
friendly telemetry. Emissions imply neither awareness nor intent.
Use 8Hz own motion. Probe static nav centers 200..1500u from each
actor in 3D, as possible head targets, from current and prior pose,
and after projecting 0.75s of current lateral and forward movement.
Cap speed and clip before first static obstruction along the eye path,
no navigation guarantee. Fixed yaw and stance, no smoke in nav rays.
Support means the teammate has a geometric angle to that point.
Reverse, stale and swapped controls change only the velocity projection.
No inference that anyone occupies any probe.

Fit excluding teams, event and map (strict) or excluding teams/event
or map separately. Series intervals hold overlapping forecasts fixed.
Calls are first threshold crossing per round (score breaks ties).
Call gain is observed minus forecast, lag median seconds among successes.
Late is the median time to either member firing or exchanging HP.
Raw compares the member gaining a new static point within 12 degrees
of aim with the other player when exactly one does. The nearest 128 nav
centers are considered within 65 degrees of the current crosshair.
No_cue drops bearings but retains anonymous activity counts.

Exploratory follow-up to the direct test. Gate multiplies training-only
forecasts of clearing the first 64 ticks, having contact conditional on
that clearance, then actor among contacts. All predictions on all test
rows, no realized filters except separate diagnostic component scoring.
New_gate/risk/actor replace only the named component of gate_base with
the full model component.
Matched uses the same direct penalties (role 90, total 100) as the gate components.
Slim adds only the forward projected summary
to base at quarter scale.
Slim controls substitute only the velocity. No optimization on reserved pools.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from allaniteview16 import tracks
from andraditeview16 import advance
from camelliaview16 import first
from dahliaview16 import load, norm
from exactbridge16 import partners
from forkangle16 import Angles
from history16 import OUT
from pairpaths16 import graph
from rotateroute16 import bootstrap
from sight16 import clear
from tanzaniteview16 import dataset, fit
from varisciteview16 import ridge


def outcomes(z):
    t, ev = load()
    grid = tracks(t)
    r = z["r"]
    n = len(r)
    root = {(r, c): j for j, (r, c) in enumerate(zip(t["r"], t["tick"], strict=True))}
    key = np.array([root[p] for p in zip(r, z["tick"] - 32, strict=True)])
    x = grid[key[:, None, None], np.arange(3, 8)[None, :, None], z["i"][:, None, :]]
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    shot, give, take, death = np.full((4, n, 2), 999)
    for j, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, clock, s, v, gun, kind, hp = ev[a:b].T
        dt = clock - z["tick"][j]
        post = (dt > 0) & (dt <= 192)
        hurt = post & (kind == 0) & (hp > 0) & (gun == 1) & (s >= 0) & (v >= 0) & (s // 5 != v // 5)
        fire = post & (kind == 2) & (gun == 1)
        for m, p in enumerate(z["i"][j]):
            shot[j, m] = dt[fire & (s == p)].min(initial=999)
            give[j, m] = dt[hurt & (s == p)].min(initial=999)
            take[j, m] = dt[hurt & (v == p)].min(initial=999)
            death[j, m] = dt[post & (kind == 1) & (v == p)].min(initial=999)
    lag = np.minimum(give, take)
    assert np.array_equal(z["fire"] <= 96, shot <= 96)
    assert np.array_equal(z["lag"] <= 96, lag <= 96)
    clean = np.minimum(lag, shot).min(1)
    firsthp = (lag < lag[:, ::-1]) & (lag <= 192)
    eligible = firsthp & (clean[:, None] >= 64)
    z.update(lag=lag, shot=shot, give=give, take=take, deathlong=death, lead=clean)
    return x, dict(
        contact=eligible,
        early=firsthp,
        firstgun=(shot < shot[:, ::-1]) & (shot <= 192) & (clean[:, None] >= 64),
        safe=eligible & (give < take) & (death > 192),
        exposed=eligible & (take < give) & (shot > take),
        duo=eligible & (lag[:, ::-1] - lag <= 64),
    )


def facing(pose, v):
    delta = np.deg2rad(pose[:, 3])
    pitch = np.deg2rad(pose[:, 4])
    unit = np.c_[np.cos(delta) * np.cos(pitch), np.sin(delta) * np.cos(pitch), -np.sin(pitch)]
    dot = (unit[:, None, :] * v).sum(2) / norm(v).clip(min=1)
    return np.rad2deg(np.arccos(dot.clip(-1, 1)))


def kinetic(x):
    p = x[:, -1]
    yaw = np.deg2rad(p[:, 3])
    dx = np.diff(x[:, :, :3], axis=1)
    speed = norm(dx[:, :, :2]) * 8
    fwd = dx[:, :, 0] * np.cos(yaw[:, None]) + dx[:, :, 1] * np.sin(yaw[:, None])
    side = -dx[:, :, 0] * np.sin(yaw[:, None]) + dx[:, :, 1] * np.cos(yaw[:, None])
    turn = np.diff(np.deg2rad(x[:, :, 3]), axis=1)
    recent = speed[:, 2:].mean(1)
    old = speed[:, :2].mean(1)
    return np.c_[
        speed / 250,
        np.abs(side) / 32,
        fwd / 32,
        np.sin(turn),
        1 - np.cos(turn),
        (speed[:, -2] > 140) & (speed[:, -1] < 60),
        (old > 140) & (recent < 80),
        (old < 80) & (recent > 140),
        np.abs(side[:, -1]) > np.abs(fwd[:, -1]),
        side[:, -1] * side[:, -2] < 0,
        np.abs(p[:, 4]) / 30,
    ]


def probes(scene, tree, x, mate):
    def eye(p):
        a = p[:, :3].copy()
        a[:, 2] += 64 - 18 * p[:, 11]
        return a

    end = x[:, -1]
    cur = eye(end)
    peer = eye(mate[:, -1])
    # Closest 128 centers. Reduce cost by focusing on current view cone.
    nearest = tree.query(end[:, :3], k=min(128, len(tree.data)))[1]
    sites = tree.data[nearest] + [0, 0, 61]
    dist = norm(sites - cur[:, None])
    err = facing(end, sites - cur[:, None])
    keep = (dist >= 200) & (dist <= 1500) & (err <= 65)

    def line(a):
        b = np.zeros_like(keep)
        orig = np.broadcast_to(a[:, None, :], sites.shape)
        if keep.any():
            b[keep] = clear(scene, orig[keep], sites[keep])
        return b

    current = line(cur)
    prior = line(eye(x[:, 2]))
    support = line(peer) & (facing(mate[:, -1], sites - peer[:, None]) <= 25) & (norm(sites - peer[:, None]) <= 1500)

    def summary(mask, angle):
        strength = np.exp(-angle / 10) * mask
        return np.c_[
            mask.mean(1),
            (mask & (angle < 12)).any(1),
            strength.max(1),
            np.minimum(1, strength.sum(1) / 4),
            (strength * support).max(1),
            (strength * (~support)).max(1),
        ]

    fixed = np.c_[
        summary(current, err), summary(current & ~prior, err), summary(keep, err), summary(prior & ~current, err)
    ]
    result = dict(fixed=fixed)
    velocity = x[:, 4, :3] - x[:, 2, :3]
    for key, vec in dict(
        full=velocity, reverse=-velocity, swapped=mate[:, 4, :3] - mate[:, 2, :3], stale=x[:, 2, :3] - x[:, 0, :3]
    ).items():
        v = vec.copy()
        v[:, 2] = 0
        v *= np.minimum(3, 187.5 / norm(v).clip(min=1))[:, None]
        later = advance(scene, cur[:, None], v[:, None])[:, 0]
        line2 = line(later)
        projected = facing(end, sites - later[:, None])
        result[key] = np.c_[
            summary(line2 & ~current, projected),
            summary(current & ~line2, err),
            summary(line2 & current, projected),
            norm(later - cur) / 187.5,
        ]
    return result


def forms(d, z, x, f):
    n = len(x)
    p = x.transpose(0, 2, 1, 3).reshape(n * 2, 5, -1)
    other = x[:, :, ::-1].transpose(0, 2, 1, 3).reshape(n * 2, 5, -1)
    maps = np.repeat(d["map"].to_numpy()[z["r"]], 2)
    fields = {}
    for name in np.unique(maps):
        tree, _ = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        angles = Angles(name, tree)
        where = np.flatnonzero(maps == name)
        for ix in np.array_split(where, 1 + len(where) // 750):
            for key, w in probes(angles.scene, tree, p[ix], other[ix]).items():
                if key not in fields:
                    fields[key] = np.zeros((2 * n, w.shape[1]))
                fields[key][ix] = w
        del angles

    def join(*values):
        return np.column_stack([a.reshape(n * 2, -1) for a in values]).reshape(n, 2, -1)

    base = f["full"]
    movement = join(base, kinetic(p))
    static = join(movement, fields.pop("fixed"))
    result = dict(base=base, movement=movement, static=static)
    for key, v in fields.items():
        result[key] = join(static, v)
    result["no_cue"] = join(f["counts"], kinetic(p), static[:, :, movement.shape[-1] :], fields["full"])
    z["opening"] = fields["full"][:, 1].reshape(n, 2) > 0
    z["distance"] = norm(x[:, -1, 0, :3] - x[:, -1, 1, :3])
    result["slim"] = join(base, fields["full"] * 0.25)
    for name in ("stale", "swapped", "reverse"):
        result["slim_" + name] = join(base, fields[name] * 0.25)
    return result


def evaluate(d, z, labels, results, signed, rows):
    r = z["r"]
    scopes = dict(
        all=r >= 0,
        step=z["activity"][:, :, 0].any(1),
        gun=z["activity"][:, :, 1].any(1),
        none=~z["activity"].any((1, 2)),
        opening=z["opening"].any(1),
        near=z["distance"] < 600,
        far=z["distance"] >= 600,
        no_team=~z["team"],
    )
    for split, preds in results.items():
        for scope, use in scopes.items():
            if split != "strict" and scope != "all":
                continue
            ci = bootstrap(d, r[use])
            for j, (task, y) in enumerate(labels.items()):
                if scope != "all" and task != "contact":
                    continue
                errors = {}
                for key, (s, p) in preds.items():
                    diff = p[use, :, j] - y[use]
                    errors[key] = dict(
                        joint=(diff**2).sum(1) + diff.sum(1) ** 2,
                        role=(s[use, j] - signed[use, j]) ** 2,
                        frequency=diff.sum(1) ** 2,
                    )
                for key in errors:
                    if key == "full" or (
                        (split != "strict" or scope != "all" or task != "contact") and key not in ("base", "static")
                    ):
                        continue
                    for mode in errors[key]:
                        if mode != "joint" and (scope != "all" or task != "contact"):
                            continue
                        a = errors["full"][mode]
                        b = errors[key][mode]
                        rows.append(
                            dict(
                                split=split,
                                scope=scope,
                                task=task,
                                mode=mode,
                                ref=key,
                                n=len(a),
                                events=y[use].sum(),
                                score=a.mean(),
                                base=b.mean(),
                                **ci(b - a),
                            )
                        )
    # Rates when one teammate is projected to see a new static point.
    a = np.flatnonzero(z["opening"].sum(1) == 1)
    b = z["opening"][a].argmax(1)
    for name, y in labels.items():
        hit = y[a, b].astype(float)
        other = y[a, 1 - b].astype(float)
        rows.append(
            dict(
                split="raw",
                scope="one_open",
                task=name,
                n=len(a),
                events=hit.sum(),
                rate=hit.mean(),
                control=other.mean(),
                **bootstrap(d, r[a])(hit - other),
            )
        )


def hurdle(d, z, y, features, results, rows):
    # Compare a delayed exchange model that must first clear an early-action gate.
    r = z["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, g = np.unique(demo, return_index=True, return_inverse=True)
    maps = d["map"].to_numpy()[r[idx]]
    folds = dict(
        strict=list(partners(d, r[idx], 0, "both", True)),
        teams=list(partners(d, r[idx], 0, "both", False)),
        maps=[(maps != m, maps == m) for m in np.unique(maps)],
    )
    ok = z["lead"] >= 64
    active = y["contact"].any(1)
    target = y["contact"].astype(float)
    diff = target[:, 0] - target[:, 1]
    models = {s: {} for s in folds}
    profile = {s: {} for s in folds}
    for name in ["base", "slim", "full", "swapped", "slim_swapped", "slim_reverse", "slim_stale"]:
        x = features[name]
        avg = x.mean(1)
        delta = x[:, 0] - x[:, 1]
        stay = ridge(avg, ok[:, None], r >= 0, g, folds, 100, True)
        engage = ridge(avg, active[:, None], ok, g, folds, 100, True)
        choose = ridge(delta, diff[:, None], active, g, folds, 90, False)
        if name in ("base", "slim"):
            linear_role = ridge(delta, diff[:, None], r >= 0, g, folds, 90, False)
            linear_mass = ridge(avg, active[:, None], r >= 0, g, folds, 100, True)
        for split in folds:
            a = stay[split].clip(0, 1)
            b = engage[split].clip(0, 1)
            c = choose[split].clip(-1, 1)
            role = np.column_stack([1 + c, 1 - c]) / 2
            profile[split][name] = (a, b, role)
            if name in ("base", "slim"):
                m = linear_mass[split].clip(0, 1)
                s = linear_role[split].clip(-1, 1)
                direct = np.column_stack([m + s, m - s]).clip(0, 2) / 2
                models[split]["matched_" + name] = direct / direct.sum(1, keepdims=True).clip(min=1)
            models[split]["gate_" + name] = a * b * role
            models[split]["direct_" + name] = results[split][name][1][:, :, 0]
    ci = bootstrap(d, r)
    for split, forms in models.items():
        a, b, role = profile[split]["base"]
        u, v, w = profile[split]["full"]
        forms["new_gate"] = u * b * role
        forms["new_risk"] = a * v * role
        forms["new_actor"] = a * b * w
        for pass_name, test, ref, truth, mask in [
            ("early", u[:, 0], a[:, 0], ok, r >= 0),
            ("late", v[:, 0], b[:, 0], active, ok),
            ("role", w[:, 0], role[:, 0], target[:, 0], active),
        ]:
            ea = (test[mask] - truth[mask]) ** 2
            eb = (ref[mask] - truth[mask]) ** 2
            rows.append(
                dict(
                    split=split,
                    scope="diagnostic",
                    task=pass_name,
                    ref="base",
                    mode="full",
                    n=mask.sum(),
                    events=truth[mask].sum(),
                    score=ea.mean(),
                    base=eb.mean(),
                    **bootstrap(d, r[mask])(eb - ea),
                )
            )

        def loss(key, forms=forms, target=target):
            delta = forms[key] - target
            return (delta**2).sum(1) + delta.sum(1) ** 2

        for name in forms:
            refs = ["gate_base", "direct_base"]
            if name == "gate_full":
                refs.extend(["gate_swapped", "direct_full"])
            if name == "gate_slim":
                refs.extend(
                    [
                        "gate_slim_swapped",
                        "gate_slim_reverse",
                        "gate_slim_stale",
                        "matched_base",
                        "matched_slim",
                        "direct_slim",
                    ]
                )
            for ref in refs:
                if name == ref:
                    continue
                da = loss(name)
                db = loss(ref)
                rows.append(
                    dict(
                        split=split,
                        scope="hurdle",
                        task="contact",
                        mode=name,
                        ref=ref,
                        n=len(r),
                        events=active.sum(),
                        score=da.mean(),
                        base=db.mean(),
                        **ci(db - da),
                    )
                )
    return {key: (None, v[:, :, None]) for key, v in models["strict"].items() if key.startswith("gate_")}


def calls(d, z, y, preds, rows):
    r = z["r"]
    ix = np.arange(len(r))
    for key in ["full", "base", "static", "no_cue", "slim", "gate_base", "gate_full", "gate_slim"]:
        p = preds[key][1][:, :, 0]
        actor = p.argmax(1)
        score = p.max(1)
        correct = y["contact"][ix, actor]
        for cut in [0.10, 0.15, 0.20, 0.25]:
            a = first(r, z["tick"], score, score >= cut)
            if len(a) < 10:
                continue
            h = a[correct[a]]
            selected = actor[h]
            misses = a[~correct[a]]
            rows.append(
                dict(
                    split="calls",
                    task="contact",
                    ref=key,
                    cut=cut,
                    n=len(a),
                    rounds=len(np.unique(r)),
                    events=len(h),
                    rate=correct[a].mean(),
                    pred=score[a].mean(),
                    lag=np.median(z["lag"][h, selected]) / 64 if len(h) else np.nan,
                    late=np.median(z["lead"][h]) / 64 if len(h) else np.nan,
                    premature=(z["lead"][misses] < 64).sum(),
                    other=y["contact"][misses, 1 - actor[misses]].sum(),
                    safe=y["safe"][h, selected].sum(),
                    exposed=y["exposed"][h, selected].sum(),
                    wins=z["win"][h].sum(),
                    **bootstrap(d, r[a])(correct[a] - score[a]),
                )
            )
            if key == "gate_slim" and cut == 0.20:
                old = preds["gate_base"][1][ix, actor, 0]
                for eligible in [h[y["safe"][h, selected]], h[y["exposed"][h, selected]], misses]:
                    if not len(eligible):
                        continue
                    j = eligible[(score - old)[eligible].argmax()]
                    g = d.iloc[r[j]]
                    print(
                        g.pair,
                        g["map"],
                        g["round"],
                        r[j],
                        z["tick"][j],
                        z["i"][j] + 1,
                        "pick",
                        z["i"][j, actor[j]] + 1,
                        round(score[j], 4),
                        round(old[j], 4),
                        "open",
                        z["opening"][j],
                        "shot",
                        z["shot"][j],
                        "give",
                        z["give"][j],
                        "take",
                        z["take"][j],
                        "death",
                        z["deathlong"][j],
                        "win",
                        z["win"][j],
                        flush=True,
                    )


def main():
    d, z, f, _ = dataset()
    x, y = outcomes(z)
    print("contact", len(x), y["contact"].sum(), flush=True)
    feats = forms(d, z, x, f)
    print("opening", z["opening"].sum(), flush=True)
    results, signed = fit(d, z, feats, y)
    rows = []
    evaluate(d, z, y, results, signed, rows)
    extra = hurdle(d, z, y, feats, results, rows)
    calls(d, z, y, {**results["strict"], **extra}, rows)
    pd.DataFrame(rows).to_csv(OUT / "brookiteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
