"""Linarite. Does horizontal tracking or vertical correction buy more lead?

Development only. Repeat Serandite's helper population and Roselite's
anonymous screen estimates. First estimated single rival screen after an
empty reading, 8 to 40 ticks after a fresh teammate wound, no helper
fire in the preceding 32 ticks. One episode per helper per round. Refit
at eight and sixteen ticks after contact among helpers who have not fired,
still alive in active rounds. The landmarks overlap. Later contact and
survival of the particular rival are not eligibility conditions.

Measure first firearm discharge and positive gun damage by that helper
to the original contact on the first discharge tick over the next 32
ticks. Classify exact delays 1..8, 9..16 and 17..32 separately. Late is
9..32 (strictly over 125 ms). Long is 17..32 (over 250 ms). No shot or
an earlier shot is a negative for the prospective late and long targets.
Any target covers all three bins. A shot can hit another player. The
demo does not tell us what the helper perceived, intended or aimed at.
Win and helper survival follow Serandite, with survival through 32 ticks
or round end. Trade requires that rival's gun kill on the wounded ally
then a return gun kill on this helper's first discharge. Hold means the
original contact on screen another eight ticks later.

Use Roselite's nine map, smoke and camera checked rays to estimate the
angular center of one anonymous on-screen region. Hope of a common
region between frames does not establish an identity match. Inputs
exclude hidden rival states, IDs and future information. Actual target
matching and exact shot timing are outcomes and scoring subsets only.
Base uses current size, 3D aim, movement, stop, weapon status and
anonymous screens. Snapshot adds magnitudes of horizontal and vertical
error at both ends of the latest eight ticks and absolute yaw and pitch
changes. Horizontal adds signed horizontal tracking dynamics, Vertical
adds the corresponding pitch dynamics. Combine adds both. Measure angular
velocity, crossing, linear continuation, normalized residual and whether
turning toward the previous error. Distinguish aim rotation from apparent
motion, which also reflects helper translation and changing cover.
Controls reflect the prior error along one axis, or replace prior error
by that implied by frozen world bearing. Drift repeats Roselite's radial
features since first contact. No causal or input-key interpretation.

Primary compares Horizontal to Vertical for first-shot Impact among late
discharges at +8. Fit conditional accuracy using only training shots,
first across all 32 ticks, then among late shots. Evaluate the latter
on held late shots. Neither model sees realized held timing. Only joint
forecasts use every eligible case including no shot. A competing-event
test stages late and long impact via the predicted chance of still
waiting (helper alive, no fire and active play at 8 or 16 ticks), times
the impact chance conditional on waiting. Both fits use training cases
only. No future contact information enters forecasts.

Strict excludes both teams, event and map. Teams permits map. Maps
excludes map alone. Gains are Brier reductions, intervals resample
whole series 5000 times at fixed forecasts. Alerts use joint outcomes
at one earliest crossing per round, highest score then first row on
ties. Lead is seconds on true positives. Replay examples use absolute
reading ticks and one-based helper slots. Exploratory comparisons,
overlapping rounds, screen approximations and limited late samples.
"""

import numpy as np
import pandas as pd
from roseliteview16 import (
    OUT,
    bootstrap,
    contacts,
    designs,
    events,
    first,
    folds,
    load,
    logits,
    read,
    sample,
    scale,
    views,
    window,
    wrap,
)
from scipy.special import expit

FILE = OUT / "linariteview.csv"


def target(z, q, s):
    r, j, who, now, lag = [q[k] for k in ("r", "j", "who", "now", "lag")]
    a, e = window(z["raw"], r, now, 32)
    _, when, src, dst, g, kind, hp = e.T
    dt = when - now[a]
    own = (src == j[a]) & (g == 1)
    initial = own & (dt == lag[a])

    def present(flag):
        return np.bincount(a[flag], minlength=len(j)) > 0

    shot = present(initial & (kind == 2))
    np.testing.assert_array_equal(shot, lag <= 32)
    damage = initial & (kind == 0) & (dst >= 0) & (hp > 0) & (src // 5 != dst // 5)
    hit = present(damage & (dst == who[a]))
    kill = present(initial & (kind == 1) & (dst == who[a]))
    np.testing.assert_array_equal(s["impact"], hit & (lag <= 16))
    early = lag <= 8
    mid = (lag > 8) & (lag <= 16)
    long = (lag > 16) & shot
    late = mid | long

    def waiting(time):
        return (q["fall"] - q["age_read"] > time) & (q["end"] - q["age_read"] > time) & (lag > time)

    waiting8 = waiting(8)
    waiting16 = waiting(16)
    assert (late <= waiting8).all() and (long <= waiting16).all()
    return dict(
        impact=hit,
        shot=shot,
        early=hit & early,
        middle=hit & mid,
        long=hit & long,
        late=hit & late,
        early_shot=early,
        middle_shot=mid,
        long_shot=long,
        late_shot=late,
        waiting8=waiting8,
        waiting16=waiting16,
        any_hit=present(damage),
        fatal=kill,
        trade=kill & q["can_trade"] & (q["shot"] > q["victim"]),
        safe=s["safe"],
        win=s["win"],
    )


def delta_features(previous, current, turn, radius, shown):
    change = current - previous
    world = change + turn
    projected = current + change
    closing = np.abs(previous) - np.abs(current)
    # World drift and turn have the same sign when following a moving bearing.
    return (
        shown[:, None]
        * np.c_[
            abs(change).clip(max=12),
            np.exp(-abs(change) / 2),
            closing.clip(-12, 12),
            previous * current < 0,
            np.exp(-abs(projected) / 2),
            abs(projected) <= radius,
            (turn * previous > 0) & (abs(turn) > 0.5),
            (world * turn > 0) & (abs(world) > 0.5),
            abs(world).clip(max=12),
        ]
    )


def trajectories(q, x, b, cur, last, origin):
    projected = designs(q, x, cur, origin)
    age = q["age"] + q["age_read"]

    def pose(lag):
        return b["x"][q["u"], b["off"].searchsorted(age - lag), q["j"]]

    now = pose(0)
    previous = pose(8)
    turn = np.c_[wrap(now[:, 3] - previous[:, 3]), -now[:, 4] + previous[:, 4]]
    start = last["center"]
    end = cur["center"]
    valid = cur["active"] & last["active"]
    radius = cur["radius"]
    static = [projected["aim"], abs(turn).clip(max=15), valid]
    for a in (cur, last):
        gap = abs(a["center"])
        static.extend(
            [
                gap.clip(max=12),
                a["active"][:, None] * np.exp(-gap / 2),
                (gap <= a["radius"][:, None]) & a["active"][:, None],
            ]
        )
    snapshot = np.column_stack(static)

    def axis(source, k):
        return delta_features(source[:, k], end[:, k], turn[:, k], radius, valid)

    h = axis(start, 0)
    v = axis(start, 1)
    combined = np.c_[snapshot, h, v]
    frozen = end + turn
    # Symmetric low-dimensional alternative using only the linear continuation.
    compact = np.c_[snapshot, h[:, [1, 4]], v[:, [1, 4]]]
    forms = dict(
        base=projected["aim"],
        drift=projected["drift"],
        snapshot=snapshot,
        horizontal=np.c_[snapshot, h],
        vertical=np.c_[snapshot, v],
        combine=combined,
        compact=compact,
        flip_h=np.c_[snapshot, axis(-start, 0)],
        flip_v=np.c_[snapshot, axis(-start, 1)],
        fixed_h=np.c_[snapshot, axis(frozen, 0)],
        fixed_v=np.c_[snapshot, axis(frozen, 1)],
    )
    assert all(np.isfinite(a).all() for a in forms.values())
    q.update(
        h0=start[:, 0],
        h1=end[:, 0],
        v0=start[:, 1],
        v1=end[:, 1],
        tracked=valid,
        turn_h=turn[:, 0],
        turn_v=turn[:, 1],
        radius=radius,
    )
    return forms


def build(d, z, b, t, view, wall, rows):
    q0, _, _, a0, _ = sample(d, z, b, t, view, wall, 0, rows)
    prior = q0
    region = a0

    def join(old, current, features):
        keys = old["r"] * 10 + old["j"]
        assert (np.diff(keys) > 0).all()
        query = current["r"] * 10 + current["j"]
        ids = np.searchsorted(keys, query)
        np.testing.assert_array_equal(keys[ids], query)
        return {key: value[ids] for key, value in features.items()}

    panels = []
    for delay in (8, 16):
        q, s, x, a, m = sample(d, z, b, t, view, wall, delay, rows)
        y = target(z, q, s)
        same = view[q["u"], q["k"] + delay // 8 - 1, q["j"], q["who"]] & m["same"]
        last = join(prior, q, region)
        original = join(q0, q, a0)
        forms = trajectories(q, x, b, a, last, original)
        visible = q["tracked"]
        h = abs(q["h1"] - q["h0"])
        v = abs(q["v1"] - q["v0"])
        stable = visible & (h <= 1) & (v <= 1)
        aligned = visible & (abs(q["h1"]) <= q["radius"]) & (abs(q["v1"]) <= q["radius"])
        masks = dict(
            all=m["all"],
            first=m["first"],
            visible=visible,
            same=same,
            full=m["full"] & visible,
            small=m["small"] & visible,
            large=m["large"] & visible,
            quiet=m["free"],
            stopped=m["stopped"],
            moving=m["moving"],
            scoped=m["scoped"],
            unscoped=~m["scoped"],
            t=m["t"],
            ct=m["ct"],
            stable=stable,
            changing=visible & ~stable,
            aligned=aligned,
            stable_aim=aligned & stable,
            moving_aim=aligned & ~stable,
            crossing_h=visible & (q["h1"] * q["h0"] < 0),
            crossing_v=visible & (q["v1"] * q["v0"] < 0),
            following_h=visible & (h <= 1) & (abs(q["turn_h"]) >= 1),
            following_v=visible & (v <= 1) & (abs(q["turn_v"]) >= 1),
            lost=~a["active"],
            closing_h=visible & (abs(q["h0"]) - abs(q["h1"]) >= 1),
            closing_v=visible & (abs(q["v0"]) - abs(q["v1"]) >= 1),
        )
        y["hold"] = view[q["u"], q["k"] + delay // 8 + 1, q["j"], q["who"]]
        panels.append((delay, q, y, forms, masks))
        prior = q
        region = a
    return panels


def forecast(x, y, group, cv):
    names = list(y)
    truth = np.column_stack(list(y.values())).astype(float)
    conditional = ["impact", "any_hit", "fatal"]
    headings = np.column_stack([y[key] for key in conditional]).astype(float)
    p = {name: np.full_like(truth, np.nan) for name in x}
    acc = {name: np.full_like(headings, np.nan) for name in x}
    late = {name: np.full_like(headings, np.nan) for name in x if name not in ("fixed_h", "fixed_v")}
    stage = np.full_like(truth, np.nan)
    for train, test in cv:
        tr, te = train[group], test[group]
        assert not (tr & te).any() and np.isnan(p["base"][te]).all()

        def predict(value, subset, targets, te=te):
            a, b = scale(value, subset, te)
            return expit(b @ logits(a, targets[subset], steps=14))

        for key, value in x.items():
            p[key][te] = predict(value, tr, truth)
            acc[key][te] = predict(value, tr & y["shot"], headings)
            if key in late:
                late[key][te] = predict(value, tr & y["late_shot"], headings)
        stage[te] = p["combine"][te]
        for label, at in (("late", "waiting8"), ("long", "waiting16")):
            conditional_p = predict(x["combine"], tr & y[at], truth[:, [names.index(label)]])
            stage[te, names.index(label)] = conditional_p[:, 0] * p["combine"][te, names.index(at)]
    p["stage"] = stage
    assert all(np.isfinite(q).all() for q in [*p.values(), *acc.values(), *late.values()])
    return dict(joint=(p, truth, names), accuracy=(acc, headings, conditional), late_fit=(late, headings, conditional))


def stats(rows, d, q, y, m, delay):
    for scope, mask in m.items():
        if not mask.any():
            continue
        by = {}
        for label, shots in (("all", "shot"), ("fast", "early_shot"), ("later", "late_shot"), ("far", "long_shot")):
            fired = mask & y[shots]
            by[label + "_rate"] = y["impact"][fired].mean() if fired.any() else np.nan
        rows.append(
            dict(
                kind="groups",
                scope=scope,
                delay=delay,
                n=mask.sum(),
                rounds=len(np.unique(q["r"][mask])),
                **{key: target[mask].sum() for key, target in y.items()},
                **by,
            )
        )
    for a, b in (("stable", "changing"), ("stable_aim", "moving_aim"), ("following_h", "following_v")):
        if not (m[a] | m[b]).any():
            continue
        for scope, mask in (("all", m["all"]), ("shots", y["shot"]), ("late", y["late_shot"])):
            use = mask & (m[a] | m[b])
            if min((use & m[a]).sum(), (use & m[b]).sum()) < 8:
                continue
            g, levels = pd.factorize(d.series.iloc[q["r"][use]])
            n = len(levels)
            draws = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)

            def rate(group, v, g=g, draws=draws):
                total = np.bincount(g, group)
                values = np.bincount(g, group * v)
                mass = draws @ total
                return values.sum() / total.sum(), (draws @ values) / np.where(mass > 0, mass, np.nan)

            for key in ("impact", "win") if scope != "all" else ("impact", "late", "shot", "win"):
                left, l = rate(m[a][use], y[key][use])
                right, r = rate(m[b][use], y[key][use])
                low, high = np.nanquantile(l - r, [0.025, 0.975])
                rows.append(
                    dict(
                        kind="contrast",
                        delay=delay,
                        scope=scope,
                        model=a,
                        ref=b,
                        target=key,
                        n=(use & m[a]).sum(),
                        comparison=(use & m[b]).sum(),
                        observed=left,
                        base=right,
                        gain=left - right,
                        low=low,
                        high=high,
                        series=n,
                    )
                )


def calls(rows, d, q, y, p, keys, delay):
    r = q["r"]
    for target, levels in (("impact", (0.2, 0.35)), ("late", (0.10, 0.15, 0.2)), ("long", (0.05, 0.10))):
        for model in ("snapshot", "horizontal", "combine", "stage"):
            if target == "impact" and model == "stage":
                continue
            prob = p[model][:, keys.index(target)]
            for cut in levels:
                ix = first(r, q["now"], prob, prob >= cut)
                if not len(ix):
                    continue
                good = ix[y[target][ix]]
                lag = q["lag"][good]
                rows.append(
                    dict(
                        kind="call",
                        delay=delay,
                        scope="all",
                        target=target,
                        model=model,
                        n=len(ix),
                        rounds=len(np.unique(r)),
                        cut=cut,
                        pred=prob[ix].mean(),
                        observed=len(good) / len(ix),
                        hits=len(good),
                        miss=len(ix) - len(good),
                        lead=np.median(lag) / 64 if len(good) else np.nan,
                        early=y["early"][ix].sum(),
                        early_shot=y["early_shot"][ix].sum(),
                        late_shot=y["late_shot"][ix].sum(),
                        long_shot=y["long_shot"][ix].sum(),
                        win=y["win"][ix].sum(),
                    )
                )
                if model != "combine" or target != "late" or cut != 0.15 or delay != 8:
                    continue
                for label, ok in dict(hit=y["late"], miss=y["late_shot"] & ~y["late"], early=y["early_shot"]).items():
                    sub = ix[ok[ix] & q["tracked"][ix]]
                    if not len(sub):
                        continue
                    j = sub[prob[sub].argmax()]
                    game = d.iloc[r[j]]
                    print(
                        "example",
                        label,
                        game.pair,
                        game["map"],
                        game["round"],
                        q["now"][j],
                        "CT" if q["j"][j] >= 5 else "T",
                        q["j"][j] % 5 + 1,
                        round(float(prob[j]), 3),
                        {
                            k: round(float(q[k][j]), 3)
                            for k in ("h0", "h1", "v0", "v1", "turn_h", "turn_v", "radius", "lag")
                        },
                        "win",
                        int(y["win"][j]),
                        flush=True,
                    )


def evaluate(rows, d, q, y, m, predictions, delay, split):
    tests = [
        ("horizontal", "vertical"),
        ("horizontal", "snapshot"),
        ("vertical", "snapshot"),
        ("horizontal", "flip_h"),
        ("vertical", "flip_v"),
        ("horizontal", "fixed_h"),
        ("vertical", "fixed_v"),
        ("combine", "snapshot"),
        ("combine", "horizontal"),
        ("combine", "vertical"),
        ("combine", "drift"),
        ("combine", "base"),
        ("snapshot", "base"),
        ("compact", "combine"),
        ("stage", "combine"),
    ]
    for kind, (p, truth, names) in predictions.items():
        if split == "strict" and kind == "joint":
            calls(rows, d, q, y, p, names, delay)
        domain = m["all"] if kind == "joint" else y["late_shot"] if kind == "late_fit" else y["shot"]
        j = names.index("impact")
        print(
            delay,
            split,
            kind,
            domain.sum(),
            {
                key: round(float(((v[domain, j] - truth[domain, j]) ** 2).mean()), 6)
                for key, v in p.items()
                if key in ("base", "horizontal", "vertical", "snapshot", "combine")
            },
            flush=True,
        )
        masks = dict(
            all=domain,
            first=domain & m["first"],
            visible=domain & m["visible"],
            same=domain & m["same"],
            quiet=domain & m["quiet"],
            unscoped=domain & m["unscoped"],
        )
        if kind != "joint":
            masks.update(
                early=domain & y["early_shot"],
                middle=domain & y["middle_shot"],
                late=domain & y["late_shot"],
                long=domain & y["long_shot"],
            )
        for scope, mask in masks.items():
            if mask.sum() < 25:
                continue
            if split != "strict" and scope not in ("all", "late"):
                continue
            if delay > 8 and scope not in ("all", "early", "late", "long"):
                continue
            if scope == "late" and kind == "late_fit":
                continue
            ci = bootstrap(d, q["r"][mask])
            for model, ref in tests:
                if model not in p or ref not in p:
                    continue
                if scope not in ("all", "late") and (model, ref) not in (
                    ("horizontal", "vertical"),
                    ("combine", "snapshot"),
                ):
                    continue
                for j, key in enumerate(names):
                    if model == "stage" and key not in ("late", "long"):
                        continue
                    if key in ("waiting8", "waiting16", "middle", "middle_shot"):
                        continue
                    if (
                        key != "impact"
                        and kind != "joint"
                        and (scope != "all" or split != "strict" or model != "horizontal")
                    ):
                        continue
                    if kind == "joint" and key != "impact":
                        if scope != "all" or key not in (
                            "late",
                            "long",
                            "shot",
                            "late_shot",
                            "early",
                            "trade",
                            "win",
                            "safe",
                            "hold",
                        ):
                            continue
                        if model != "stage" and (model, ref) not in (
                            ("horizontal", "vertical"),
                            ("combine", "snapshot"),
                            ("combine", "base"),
                        ):
                            continue
                    diff = (p[model][mask, j] - truth[mask, j]) ** 2
                    old = (p[ref][mask, j] - truth[mask, j]) ** 2
                    rows.append(
                        dict(
                            kind=kind,
                            scope=scope,
                            delay=delay,
                            split=split,
                            target=key,
                            model=model,
                            ref=ref,
                            n=mask.sum(),
                            rounds=len(np.unique(q["r"][mask])),
                            score=diff.mean(),
                            base=old.mean(),
                            pred=p[model][mask, j].mean(),
                            observed=truth[mask, j].mean(),
                            **ci(old - diff),
                        )
                    )


def main():
    d, z = load()
    b = read()
    rows = []
    view, wall = views(d, z, b)
    t = events(z, b, contacts(d, z, b, view, rows))
    panels = build(d, z, b, t, view, wall, rows)
    for delay, q, y, x, m in panels:
        stats(rows, d, q, y, m, delay)
        group, plan = folds(d, q["r"])
        for split, cv in plan.items():
            use = {
                name: value
                for name, value in x.items()
                if split == "strict" or name not in ("fixed_h", "fixed_v", "flip_h", "flip_v", "compact")
            }
            predictions = forecast(use, y, group, cv)
            evaluate(rows, d, q, y, m, predictions, delay, split)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
