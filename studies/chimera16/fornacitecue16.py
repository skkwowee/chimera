"""Fornacite. Can a pair move off a firing line and keep covering it?

Development spectator analysis only. Carminite at a fixed reading:
a preplant firearm wound starts an eight-tick grid through +56 ticks,
reset on newer wounds. Each living shooter fired within eight ticks.
Keep their two closest living opponents in horizontal aim if both
within ten degrees. Debounce as in Carminite. Freeze this trio and
follow for eight ticks without requiring further shots or persistence
in the shooter's aim. The update can be censored by round end or any
trio death. Keep these as negative cases for initial forecasts.

Consider pairs initially overlapping at Carminite's torso-to-eye
vertical intervals and nominal ten-unit horizontal radii. A lateral
exit requires exceeding that horizontal limit at the update, both in
the observed scene and when moving only the targets' horizontal
positions perpendicular to their initial bearings, with shooter,
range component and height fixed. Persist means overlap remains.
Separate vertical or other breaks. This is a motion decomposition,
not an intervention. Count departures after freezing each teammate
separately. Ground spacing is relative to an observer and is not
the same as distance between teammates.

From each target toward the shooter, check a ray to the body and
one to the eye. Require map clearance, a smoke approximation, no
flash proxy and nominal camera frame. Shared means both have a
screen. Cover requires both also within ten horizontal degrees of
the shooter, tight uses five. Clear additionally rejects a ray if
it intersects a ten-unit vertical cylinder around the teammate,
feet to eye plus five. Compare five and fifteen units. A cylinder
is an approximation, not a claim about an engine hitbox, visibility,
penetration, or actual friendly interference. No player advice.

Main comparisons use the fixed initial overlap, all three alive at
the update. Contrast lateral exits against persistence for retaining
existing double coverage, and attaining paired unobstructed coverage.
Measure actual return fire, gun damage or kills by the two on the
same shooter, a two-target hit on one discharge in the next eight
ticks, and both surviving through +32 ticks from update or round end.
Also inspect rates without hits to either from this shooter between
readings and after removing held baseline expectations. Excluding
deaths at update selects survivors. Outcomes can overlap and do
not identify what anyone saw, heard or intended. Positive or negative
associations with round outcome do not prove a tactical benefit.

Forecast from the initial reading across all trios, then score on
the initially overlapping subset too. Spread requires all three
alive and horizontal separation beyond the width at update. Open
additionally requires both covering. Base uses current geometry,
screens, obstruction, health, equipment, movement speed and recent
activity. Lateral adds projected separation after eight ticks of
sideways motion estimated over the preceding eight. Reverse inverts
that motion, Depth keeps only forward motion, Swap exchanges the
two player velocities. Full extrapolates the three players together.
Stages multiply estimated Spread and conditional cover among spread
training examples. No later state enters initial forecasts. Evaluate
actual return, survival and pair-side win. Strict excludes both teams,
tournament and map, Teams allows map, Maps excludes only map.
Use 5000 whole-series bootstrap samples holding forecasts fixed.
First alert per round, highest score on ties. Absolute replay ticks,
one-based team slots at 64 Hz. Exploratory.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from carminitecue16 import (
    OUT,
    bearing,
    body,
    bootstrap,
    clocks,
    eye,
    first,
    folds,
    line,
    load,
    logits,
    norm,
    outcomes,
    read,
    scale,
    window,
    wrap,
)
from pyromorphiteview16 import TriangleMesh, camera, clear, clouds, obscured, rtcore_scene
from scipy.special import expit

FILE = OUT / "fornacitecue.csv"


def sample(rows, d, z):
    b = read()
    q, x, prev = clocks(rows, b, z)
    keep = b["off"][q["h"]] <= 56
    q = {key: v[keep] for key, v in q.items()}
    x, prev = x[keep], prev[keep]
    r, t, v, j, f, ix, h = [q[k] for k in ("r", "t", "v", "j", "f", "ix", "h")]
    np.testing.assert_array_equal(b["off"][h + 1], b["off"][h] + 8)
    future = b["x"][ix, h + 1].astype(float)
    a = np.arange(len(r))
    ended = z["end"][r] <= t + 8
    alive = ((future[a, v, 5] > 0) & (future[a, j, 5] > 0) & (future[a, f, 5] > 0)) & ~ended
    before = outcomes(d, z, q)
    late = dict(r=r, t=t + 8, v=v, j=j, f=f)
    after = outcomes(d, z, late)
    q.update(ended=ended, live=alive, loss=~alive & ~ended, nohit=~before["either"])
    y = dict(live=alive, double=after["double"], either=after["either"], fatal=after["fatal"], win=~before["win"])
    return q, x, prev, future, y


def radius(p, end, friend):
    ray = end - p
    old = friend[:, :2] - p[:, :2]
    fraction = (ray[:, :2] * old).sum(1) / (ray[:, :2] ** 2).sum(1).clip(min=0.01)
    z = p[:, 2] + fraction * ray[:, 2]
    ok = (fraction > 0) & (fraction < 1) & (z >= friend[:, 2]) & (z <= eye(friend)[:, 2] + 5)
    return np.where(ok, norm(old - fraction[:, None] * ray[:, :2]), 999.0)


def views(d, z, q, x, future):
    r, t, v, j, f = [q[k] for k in ("r", "t", "v", "j", "f")]
    n = len(r)
    actor = np.tile(v, 2)
    slot = np.stack([np.tile(j, 2), np.tile(f, 2)], axis=1)
    valid = np.r_[np.ones(n, bool), q["live"]]
    scene_x = np.concatenate([x, future])
    frame = d.iloc[np.tile(r, 2)].reset_index(drop=True)
    frame["seconds"] = (np.r_[t, t + 8] - np.tile(z["start"][r], 2)) / 64
    bank = clouds(frame)
    raw = np.zeros((2 * n, 10, 10), bool)
    margin = np.zeros((2 * n, 2))
    for name, sub in frame.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        a = np.repeat(sub[valid[sub]], 2)
        pos = np.arange(len(a)) % 2
        from_slot = slot[a, pos]
        mate = scene_x[a, slot[a, 1 - pos]]
        start = eye(scene_x[a, from_slot])
        other = scene_x[a, actor[a]]
        space = np.zeros(len(a))
        for end in (body(other), eye(other)):
            open_ray = clear(scene, start, end) & ~obscured(bank, a, start, end)
            space = np.maximum(space, open_ray * radius(start, end, mate))
            raw[a, from_slot, actor[a]] |= open_ray
        margin[a, pos] = space
        del mesh, scene, tri
    a = np.arange(2 * n)[:, None]
    obs = camera(scene_x, raw)[a, slot, actor[:, None]]
    yaw = abs(wrap(bearing(body(scene_x[a, actor[:, None]]) - eye(scene_x[a, slot])) - scene_x[a, slot, 3]))

    def collect(indices):
        visible = obs[indices]
        aligned = visible & (yaw[indices] <= 10)
        out = dict(
            shared=visible.all(1),
            cover=aligned.all(1),
            single=aligned.any(1),
            tight=(visible & (yaw[indices] <= 5)).all(1),
        )
        for size in (5, 10, 15):
            out["clear" + str(size)] = (aligned & (margin[indices] > size)).all(1)
        return out

    return collect(slice(n)), collect(slice(n, None)), obs[:n], yaw[:n], margin[:n]


def delta(actor, player, step):
    axis = player[:, :2] - actor[:, :2]
    axis /= norm(axis)[:, None].clip(min=0.001)
    radial = (axis * step[:, :2]).sum(1)[:, None] * axis
    return step[:, :2] - radial, radial


def move(player, change):
    out = player.copy()
    out[:, : change.shape[1]] += change
    return out


def transition(q, x, future, y):
    r, v, j, f = [q[k] for k in ("r", "v", "j", "f")]
    a = np.arange(len(r))
    before, overlap = line(x[a, v], x[a, j], x[a, f])
    after, persist = line(future[a, v], future[a, j], future[a, f])
    main = move(x[a, j], delta(x[a, v], x[a, j], future[a, j] - x[a, j])[0])
    mate = move(x[a, f], delta(x[a, v], x[a, f], future[a, f] - x[a, f])[0])
    sideways, _ = line(x[a, v], main, mate)
    one, _ = line(x[a, v], main, x[a, f])
    two, _ = line(x[a, v], x[a, j], mate)
    spread = q["live"] & (after[:, 1] > 1)
    away = spread & (sideways[:, 1] > 1)
    remain = persist & q["live"]
    exterior = q["live"] & ~remain & ~away
    q.update(
        overlap=overlap,
        away=away,
        remain=remain,
        other=exterior,
        solo=away & ((one[:, 1] > 1) ^ (two[:, 1] > 1)),
        joint=away & (one[:, 1] <= 1) & (two[:, 1] <= 1),
        either_moves=away & (one[:, 1] > 1) & (two[:, 1] > 1),
        prior_ratio=before[:, 1],
        later_ratio=after[:, 1],
        lateral_ratio=sideways[:, 1],
    )
    y.update(spread=spread, open=spread & y["cover"], free=spread & y["clear10"])
    return before


def events(z, q, y):
    r, t, v, j, f = [q[k] for k in ("r", "t", "v", "j", "f")]
    a, e = window(z["raw"], r, t - 32, 56)
    _, at, src, dst, g, k, h = e.T
    dt = at - t[a]
    gun = (g == 1) & (src >= 0)
    pair = (src == j[a]) | (src == f[a])
    shot = gun & (k == 2) & pair
    reply = gun & pair & (dst == v[a]) & (k == 0) & (h > 0)

    def count(mask):
        return np.bincount(a[mask], minlength=len(r))

    def first_time(mask):
        out = np.full(len(r), 999)
        np.minimum.at(out, a[mask], dt[mask])
        return out

    past = dt <= 0
    follow = (dt > 8) & (dt <= 24)
    early = (dt > 0) & (dt <= 16)
    both = (count(follow & shot & (src == j[a])) > 0) & (count(follow & shot & (src == f[a])) > 0)
    y.update(
        two_fire=both,
        fire=count(follow & shot) > 0,
        reply=count(follow & reply) > 0,
        finish=count(follow & gun & pair & (dst == v[a]) & (k == 1)) > 0,
        safe=(z["fall"][r, j] > t + 40) & (z["fall"][r, f] > t + 40),
        counter=count(early & reply) > 0,
    )
    q.update(
        hit_tick=first_time(early & reply),
        jfire=count(past & shot & (src == j[a])),
        ffire=count(past & shot & (src == f[a])),
        outgoing=count(past & reply),
    )


def designs(q, x, prev, obs, yaw, margin, geometry, initial):
    r, v, j, f = [q[k] for k in ("r", "v", "j", "f")]
    a = np.arange(len(r))
    shooter, main, mate = x[a, v], x[a, j], x[a, f]

    def person(k):
        here = x[a, k]
        return np.c_[here[:, 5:12], here[:, 14], norm(here[:, :3] - prev[a, k, :3])]

    def aim(k, i):
        target = x[a, k]
        ray = body(target) - eye(shooter)
        error = abs(wrap(bearing(ray) - shooter[:, 3]))
        return np.c_[
            person(k),
            obs[:, i],
            np.log1p(yaw[:, i]),
            yaw[:, i] <= 5,
            yaw[:, i] <= 10,
            np.exp(-yaw[:, i] / 3),
            np.log1p(norm(ray)),
            error,
            margin[:, i].clip(max=25),
        ]

    live = x[:, :, 5] > 0
    friend = np.arange(10)[None, :] // 5 == v[:, None] // 5
    base = np.c_[
        v // 5,
        (friend & live).sum(1),
        (~friend & live).sum(1),
        q["recent"],
        q["injury"],
        q["gap"],
        q["count"],
        q["jfire"],
        q["ffire"],
        q["outgoing"],
        person(v),
        aim(j, 0),
        aim(f, 1),
        geometry,
        initial["shared"],
        initial["cover"],
        initial["clear10"],
    ]
    displacement = x[:, :, :3] - prev[:, :, :3]
    front = displacement[a, j]
    other = displacement[a, f]
    first_side, first_depth = delta(shooter, main, front)
    second_side, second_depth = delta(shooter, mate, other)

    def forward(change1, change2, observer):
        future1 = move(main, change1)
        future2 = move(mate, change2)
        state, _ = line(observer, future1, future2)
        return np.c_[base, state, q["overlap"] & (state[:, 1] > 1), state[:, 1] - geometry[:, 1]]

    return dict(
        base=base,
        lateral=forward(first_side, second_side, shooter),
        depth=forward(first_depth, second_depth, shooter),
        reverse=forward(-first_side, -second_side, shooter),
        swap=forward(delta(shooter, main, other)[0], delta(shooter, mate, front)[0], shooter),
        full=forward(front, other, move(shooter, displacement[a, v])),
    )


def refit(models, y, group, cv, strict):
    names = ["live", "spread", "open", "cover", "free", "double", "counter", "safe", "win"]
    truth = np.column_stack([y[key] for key in names]).astype(float)
    forecasts = {}
    for model, matrix in models.items():
        if not strict and model not in ("base", "lateral", "full"):
            continue
        pred = np.full_like(truth, np.nan)
        stage = np.full(len(truth), np.nan)
        for train, test in cv:
            tr, te = train[group], test[group]
            assert np.isnan(pred[te]).all() and not (tr & te).any()
            left, right = scale(matrix, tr, te)
            pred[te] = expit(right @ logits(left, truth[tr], steps=12))
            ytrain = y["cover"][tr & y["spread"], None].astype(float)
            beta = logits(left[y["spread"][tr]], ytrain, steps=12)
            stage[te] = pred[te, names.index("spread")] * expit(right @ beta)[:, 0]
        assert np.isfinite(pred).all() and np.isfinite(stage).all()
        forecasts[model] = dict(zip(names, pred.T, strict=True), stage=stage)
    return forecasts


def groups(q, initial):
    each = np.ones(len(q["r"]), bool)
    earliest = first(q["r"], q["t"], np.zeros(len(each)), q["overlap"])
    eligible = q["overlap"]
    out = dict(
        all=each,
        overlap=eligible,
        first=np.isin(np.arange(len(each)), earliest),
        nonoverlap=~eligible,
        covered=eligible & initial["cover"],
        seen=eligible & initial["shared"],
        clean=q["clean"] & eligible,
    )
    for name in ("loss", "ended", "live", "away", "remain", "other", "solo", "joint", "either_moves"):
        out[name] = eligible & q[name]
    for name in ("away", "remain"):
        out[name + "_covered"] = out[name] & initial["cover"]
        out[name + "_seen"] = out[name] & initial["shared"]
        out[name + "_nohit"] = out[name] & q["nohit"]
        out[name + "_clean"] = out[name] & q["clean"]
    assert np.array_equal(out["away"].astype(int) + out["remain"] + out["other"], out["live"].astype(int))
    return out


def contrast(rows, d, q, y, m, base=None):
    for suffix in ("", "_covered", "_seen", "_clean", "_nohit"):
        a = m["away" + suffix]
        b = m["remain" + suffix]
        ix = a | b
        assert a.any() and b.any() and not (a & b).any()
        g, series = pd.factorize(d.series.iloc[q["r"][ix]])
        n = len(series)
        draws = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)

        def estimate(values, arm, draws=draws, ix=ix, g=g):
            count = draws @ np.bincount(g, arm[ix])
            total = draws @ np.bincount(g, (values * arm)[ix])
            return total / np.where(count > 0, count, np.nan)

        for key in (
            "double",
            "either",
            "fatal",
            "shared",
            "cover",
            "tight",
            "clear5",
            "clear10",
            "clear15",
            "single",
            "fire",
            "two_fire",
            "reply",
            "finish",
            "safe",
            "win",
        ):
            if base is not None and key not in base:
                continue
            values = y[key].astype(float)
            if base is not None:
                values -= base[key]
            observed = values[a].mean()
            reference = values[b].mean()
            lo, hi = np.nanquantile(estimate(values, a) - estimate(values, b), [0.025, 0.975])
            rows.append(
                dict(
                    kind="contrast" if base is None else "residual",
                    scope="away" + suffix,
                    n=a.sum(),
                    comparison=b.sum(),
                    target=key,
                    observed=observed,
                    base=reference,
                    gain=observed - reference,
                    low=lo,
                    high=hi,
                    series=n,
                )
            )


def assess(rows, d, q, y, p, m, split):
    tests = [
        ("lateral", "base"),
        ("lateral", "reverse"),
        ("lateral", "depth"),
        ("lateral", "swap"),
        ("full", "base"),
        ("full", "lateral"),
    ]
    for scope in ("all", "overlap", "covered", "first", "clean", "seen"):
        if split != "strict" and scope not in ("all", "overlap"):
            continue
        mask = m[scope]
        ci = bootstrap(d, q["r"][mask])

        def score(model, ref, key, head=None, old=None, scope=scope, mask=mask, ci=ci):
            head = head or key
            old = old or key
            truth = y[key][mask]
            new = p[model][head][mask]
            prior = p[ref][old][mask]
            loss = (new - truth) ** 2
            baseline = (prior - truth) ** 2
            rows.append(
                dict(
                    kind="score",
                    scope=scope,
                    split=split,
                    n=mask.sum(),
                    target=key,
                    head=head,
                    model=model,
                    ref=ref,
                    old=old,
                    pred=new.mean(),
                    observed=truth.mean(),
                    score=loss.mean(),
                    base=baseline.mean(),
                    **ci(baseline - loss),
                )
            )

        for model, ref in tests:
            if model not in p or ref not in p:
                continue
            for key in (
                ["live", "spread", "open", "cover", "free", "double", "counter", "safe", "win"]
                if scope in ("all", "overlap")
                else ["spread", "open"]
            ):
                score(model, ref, key)
            score(model, ref, "open", "stage", "stage")
        for model in ("base", "lateral", "full"):
            score(model, model, "open", "stage")
    mask = m["overlap"]
    for key in ("spread", "stage", "open", "win"):
        print(
            split,
            key,
            {
                k: round(float(((v[key][mask] - y["open" if key == "stage" else key][mask]) ** 2).mean()), 6)
                for k, v in p.items()
            },
            flush=True,
        )


def alerts(rows, d, q, y, p, m):
    r, t = q["r"], q["t"]
    for key, head, cuts in (
        ("spread", "spread", (0.3, 0.5, 0.7)),
        ("open", "open", (0.02, 0.05, 0.1)),
        ("open", "stage", (0.02, 0.05, 0.1)),
    ):
        for model in ("base", "lateral", "full"):
            prob = p[model][head]
            for cut in cuts:
                ids = first(r, t, prob, m["overlap"] & (prob >= cut))
                if not len(ids):
                    continue
                rows.append(
                    dict(
                        kind="call",
                        scope="overlap",
                        target=key,
                        head=head,
                        model=model,
                        n=len(ids),
                        rounds=len(np.unique(r[m["overlap"]])),
                        cut=cut,
                        hits=y[key][ids].sum(),
                        miss=(~y[key][ids]).sum(),
                        pred=prob[ids].mean(),
                        observed=y[key][ids].mean(),
                        lead=8 / 64,
                    )
                )
    prob = p["lateral"]["stage"]
    for name, mask in dict(
        kept=m["away_covered"] & y["cover"],
        returned=m["away"] & y["cover"] & y["reply"],
        lost=m["away_covered"] & ~y["cover"],
        hit=m["remain"] & y["double"],
        miss=m["overlap"] & ~y["open"],
    ).items():
        if not mask.any():
            continue
        i = np.flatnonzero(mask)[prob[mask].argmax()]
        game = d.iloc[r[i]]
        print(
            name,
            game.pair,
            game["map"],
            game["round"],
            t[i],
            "CT" if q["v"][i] >= 5 else "T",
            "shooter",
            q["v"][i] % 5 + 1,
            "pair",
            q["j"][i] % 5 + 1,
            q["f"][i] % 5 + 1,
            round(prob[i].item(), 4),
            {k: round(q[k][i].item(), 3) for k in ("prior_ratio", "later_ratio", "lateral_ratio")},
            {k: int(y[k][i]) for k in ("cover", "clear10", "two_fire", "reply", "finish", "double", "safe", "win")},
            flush=True,
        )


def main():
    d, z = load()
    rows = []
    q, x, prev, future, y = sample(rows, d, z)
    initial, later, obs, yaw, margin = views(d, z, q, x, future)
    y.update(later)
    geometry = transition(q, x, future, y)
    events(z, q, y)
    models = designs(q, x, prev, obs, yaw, margin, geometry, initial)
    m = groups(q, initial)
    for scope, mask in m.items():
        rows.append(
            dict(
                kind="counts",
                scope=scope,
                n=mask.sum(),
                rounds=len(np.unique(q["r"][mask])),
                series=d.series.iloc[q["r"][mask]].nunique(),
                before=initial["cover"][mask].sum(),
                unblocked=initial["clear10"][mask].sum(),
                **{k: val[mask].sum() for k, val in y.items()},
            )
        )
    print(rows[2], flush=True)
    contrast(rows, d, q, y, m)
    group, plan = folds(d, q["r"])
    for split, cv in plan.items():
        p = refit(models, y, group, cv, split == "strict")
        assess(rows, d, q, y, p, m, split)
        if split == "strict":
            alerts(rows, d, q, y, p, m)
            contrast(rows, d, q, y, m, p["base"])
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
