"""Roselite. Does 3D centering predict the first accurate helper shot?

Development only. Serandite's first estimated single-rival screen per
helper and round after another friendly player's fresh preplant wound.
No helper gunfire in the preceding 32 ticks through contact. Require
helper alive in an open round without firing through each landmark.
Read at first contact, +8 and +16 ticks separately. These overlap.
Shot is the first helper firearm discharge in the next 16 ticks.
Impact requires positive firearm damage by that helper to the initial
contact on the discharge tick. Any permits a different opposing player.
Fatal requires killing that contact then. Trade additionally requires
that rival had already gun-killed the initial teammate since the wound.
Count initial misses repaired by damage on a later tick by release +32.
This is tick association. The demo cannot identify intent, what was
perceived, the exact pellet or whether a bullet penetrated cover.

For a restricted diagnostic score first-shot accuracy among helpers
who fire. Refit in each training fold on its shots only. Forecast the
joint chance of shot and impact on the full cohort both directly and
by multiplying forecast shot probability by conditional accuracy. The
latter never sees held shots. Short is an additional conditional fit
pooling the three release times with an eight-tick shot deadline. It
uses a helper's last strictly pre-shot sample once each. Actual waiting
time to shot never enters predictors. Only case selection, scoring and
retrospective labels use later information.

Baseline Stop uses Serandite movement, health, equipment, scope, friendly
activity, public numbers and current and initial horizontal centering.
For estimated on-screen rivals only, sample three horizontal strips at
eye, between eye and torso, and torso, with half widths 4, 10, 12 units.
Test nine points separately for map, smoke and nominal camera frame.
These approximate screen extents are neither engine hitboxes nor actual
pixels. Retain one anonymous visible region nearest horizontal center.
Use angular separation and apparent spread of its visible points only.
No true target distance, hidden poses, actual opponent ID or prior to
current rival matching in predictors. Coverage adds visible counts and
bands, Size adds angular width, height and diameter and coarse scale.
Aim adds minimum 3D angular error to visible strip centroids. Flat uses
horizontal error alone. Stale uses the earlier heading on the current
region. Rotate displaces yaw by eight degrees. Relative scales error by
apparent radius with a 0.25 degree floor. Drift adds the change in
angular center and error since first contact, a one-interval linear
continuation, whether the center is approaching, and whether the
crosshair is within the current angular radius with helper speed at most
60 units/s. Settle adds that final term alone. Flip reflects the initial
center through the crosshair, preserving initial absolute errors, current
geometry and Settle. Motion may span different rivals. At zero the two
frames coincide, so omit Drift tests. No causal interpretation.

Primary Aim vs Size on Impact among shots after +8. Also compare Size
to Coverage. Secondary cases include a stricter fully exposed region,
same rival still shown (spectator), no recent injury and later shots.
Strict excludes both teams, tournament and map. Teams permits map and
Maps excludes only map. Ridge logistic models, training-only scaling.
Positive gain means Brier reduction, paired 5000 series resamples with
fixed forecasts. Calls use unconditional impact probability, one first
eligible alert per round with highest score on ties. Lead is seconds to
shot on hits. Replay examples use absolute reading ticks, one-based
team slots and subsequent ticks. All comparisons exploratory.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from seranditeview16 import (
    OUT,
    TriangleMesh,
    bearing,
    body,
    bootstrap,
    clear,
    clouds,
    contacts,
    direction,
    events,
    eye,
    first,
    folds,
    load,
    logits,
    norm,
    obscured,
    prepare,
    read,
    rtcore_scene,
    scale,
    views,
    window,
    wrap,
)

FILE = OUT / "roseliteview.csv"


def audit(rows, raw):
    r, t, j, v, g, kind, hp = raw.T
    key = (r * 10 + j) * 10**7 + t
    valid = (j >= 0) & (g == 1)
    shots = key[valid & (kind == 2)]
    hits = key[valid & (kind == 0) & (v >= 0) & (v // 5 != j // 5) & (hp > 0)]
    assert len(shots) == len(np.unique(shots))
    rows.append(
        dict(
            kind="audit",
            scope="events",
            n=len(hits),
            discharges=len(shots),
            same_tick=np.isin(hits, shots).sum(),
            one_late=np.isin(hits, shots + 1).sum(),
            one_early=np.isin(hits, shots - 1).sum(),
        )
    )


def labels(z, q, s):
    r, j, who, now, lag = [q[k] for k in ("r", "j", "who", "now", "lag")]
    w, e = window(z["raw"], r, now, 32)
    _, at, a, b, g, kind, hp = e.T
    dt = at - now[w]
    own = (a == j[w]) & (g == 1)
    deal = own & (kind == 0) & (hp > 0) & (b >= 0) & (a // 5 != b // 5)
    rival = b == who[w]
    first_tick = dt == lag[w]

    def mask(flag):
        return np.bincount(w[flag], minlength=len(j)) > 0

    shot = lag <= 16
    np.testing.assert_array_equal(shot, s["shot"])
    np.testing.assert_array_equal(mask(own & first_tick & (kind == 2)), lag <= 32)
    damage = shot & mask(first_tick & deal & rival)
    any_damage = shot & mask(first_tick & deal)
    kill = shot & mask(first_tick & own & rival & (kind == 1))
    delayed = shot & ~damage & mask((dt > lag[w]) & deal & rival)
    np.testing.assert_array_equal(damage, shot & (q["future_hit"] == lag))
    assert (damage <= any_damage).all()
    return dict(
        shot=shot,
        impact=damage,
        any_hit=any_damage,
        fatal=kill,
        trade=kill & s["trade"],
        repair=delayed,
        hit32=s["hit"],
        safe=s["safe"],
        win=s["win"],
    )


def point_cloud(d, z, q, x, v):
    """Retain only FOV-eligible, clear and smoke-free rays."""
    u, k = np.where(v)
    y = x[u, k]
    observer = x[u, q["j"][u]]
    head = eye(y)
    chest = body(y)
    origin = eye(observer)
    delta = chest - origin
    lateral = np.c_[-delta[:, 1], delta[:, 0], np.zeros(len(u))]
    lateral /= norm(lateral).clip(min=0.01)[:, None]
    spine = np.stack([head, (head + chest) * 0.5, chest], axis=1)
    bars = np.array([4, 10, 12])[:, None] * np.array([-1, 0, 1])[None, :]
    points = spine[:, :, None, :] + bars[None, :, :, None] * lateral[:, None, None, :]
    targets = points.reshape(-1, 3)
    start = np.repeat(origin, 9, axis=0)
    frame = d.iloc[q["r"][u]].reset_index(drop=True)
    frame["seconds"] = (q["now"][u] - z["start"][q["r"][u]]) / 64
    bank = clouds(frame)
    raw = np.zeros(len(start), bool)
    for name, indices in frame.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        idx = (9 * indices[:, None] + np.arange(9)).ravel()
        raw[idx] = clear(scene, start[idx], targets[idx]) & ~obscured(bank, idx // 9, start[idx], targets[idx])
        del mesh, scene, tri
    gap = targets - start
    unit = (gap / norm(gap).clip(min=0.01)[:, None]).reshape(len(u), 9, 3)
    face = direction(observer[:, 3], -observer[:, 4])
    side = direction(observer[:, 3] + 90, np.zeros(len(u)))
    vertical = np.cross(face, side)
    depth = (unit * face[:, None]).sum(2)
    across = abs((unit * side[:, None]).sum(2))
    high = abs((unit * vertical[:, None]).sum(2))
    scope = observer[:, 10, None] > 0
    inside = (across < depth * np.where(scope, 0.45, 4 / 3)) & (high < depth * np.where(scope, 0.3, 0.75))
    visible = raw.reshape(-1, 9) & inside
    direction_mean = (unit * visible[:, :, None]).sum(1)
    err = abs(wrap(bearing(direction_mean) - observer[:, 3]))
    key = np.lexsort((k, err, u))
    key = key[visible[key].any(1)]
    take = key[np.unique(u[key], return_index=True)[1]]
    shape = (len(v), 9)
    shown = np.zeros(shape, bool)
    rays = np.zeros((*shape, 3))
    shown[u[take]] = visible[take]
    rays[u[take]] = np.where(visible[take, :, None], unit[take], 0)
    assert not (shown.any(1) & ~v.any(1)).any()
    return shown, rays


def region(d, z, b, q, view, delay):
    u, j, k = q["u"], q["j"], q["k"] + delay // 8
    n = len(j)
    w = np.arange(n)
    age = q["age"] + delay
    x = b["x"][u, b["off"].searchsorted(age)]
    now = x[w, j]
    old = b["x"][u, b["off"].searchsorted(age - 8), j]
    visible = view[u, k, j]
    shown, rays = point_cloud(d, z, q, x, visible)
    active = shown.any(1)
    counts = shown.reshape(n, 3, 3).sum(2)
    bars = rays.reshape(n, 3, 3, 3).sum(2)
    bars /= norm(bars).clip(min=1.0e-7)[:, :, None]
    mean = rays.sum(1)
    mean /= norm(mean).clip(min=1.0e-7)[:, None]
    yaw = now[:, 3]
    pitch = now[:, 4]

    def extents(angle):
        low = np.where(shown, angle, np.inf).min(1)
        high = np.where(shown, angle, -np.inf).max(1)
        return np.where(active, high - low, 0)

    width = extents(wrap(bearing(rays) - yaw[:, None]))
    height = extents(np.rad2deg(np.arcsin(rays[:, :, 2].clip(-1, 1))))
    chord = norm(rays[:, :, None, :] - rays[:, None, :, :])
    diameter = 2 * np.rad2deg(
        np.arcsin((np.where(shown[:, :, None] & shown[:, None, :], chord, 0).max((1, 2)) / 2).clip(0, 1))
    )
    radius = (diameter / 2).clip(min=0.25)

    def error(az, el, flat=False):
        if flat:
            angle = abs(wrap(bearing(bars) - az[:, None]))
        else:
            face = direction(az, -el)
            cosine = (bars * face[:, None]).sum(2)
            angle = np.rad2deg(np.arccos(cosine.clip(-1, 1)))
        return np.where(counts > 0, angle, np.inf).min(1)

    full = error(yaw, pitch)
    horizontal = error(yaw, pitch, True)
    stale = error(old[:, 3], old[:, 4])
    rotated = error(yaw + np.random.default_rng(16).choice([-8.0, 8.0], n), pitch)
    # So the comparison only rotates yaw, keep selection and dimensions fixed.
    coverage = np.c_[active, counts, shown.sum(1) == 9]
    size = np.c_[
        width.clip(max=12), height.clip(max=12), np.log1p(diameter), active & (diameter >= 2), active & (diameter >= 4)
    ]
    center = np.c_[wrap(bearing(mean) - yaw), np.rad2deg(np.arcsin(mean[:, 2].clip(-1, 1))) + pitch] * active[:, None]
    return dict(
        active=active,
        size=size,
        coverage=coverage,
        diameter=diameter,
        radius=radius,
        center=center,
        full=full,
        horizontal=horizontal,
        stale=stale,
        rotated=rotated,
    )


def proximity(angle):
    return np.c_[angle <= 1, angle <= 2, angle <= 5, np.exp(-angle / 2)]


def designs(q, x, a, old):
    size = np.c_[x["stop"], a["coverage"], a["size"]]
    centering = proximity(a["full"])
    aim = np.c_[size, centering]
    relative = proximity(2 * a["full"] / a["radius"])
    gap = a["center"]
    before = old["center"]
    valid = (a["active"] & old["active"])[:, None]
    settled = (norm(gap) <= a["radius"]) & (q["speed"] <= 60)

    def trajectory(origin):
        velocity = gap - origin
        projected = norm(gap + velocity)
        return (
            valid
            * np.c_[
                norm(velocity),
                norm(origin) - norm(gap),
                projected.clip(max=30),
                np.exp(-projected / 2),
                (gap * velocity).sum(1) < 0,
                settled,
            ]
        )

    drift = trajectory(before)
    flip = trajectory(-before)
    if not q["age_read"].any():
        drift[:] = 0
        flip[:] = 0
    q.update(closing=(norm(before) - norm(gap)))
    return dict(
        move=x["stop"],
        lock=x["lock"],
        coverage=np.c_[x["stop"], a["coverage"]],
        size=size,
        absolute=np.c_[x["stop"], a["coverage"], centering],
        aim=aim,
        flat=np.c_[size, proximity(a["horizontal"])],
        rotate=np.c_[size, proximity(a["rotated"])],
        stale=np.c_[size, proximity(a["stale"])],
        relative=np.c_[aim, relative],
        drift=np.c_[aim, drift],
        settle=np.c_[aim, drift[:, -1]],
        flip=np.c_[aim, flip],
    )


def sample(d, z, b, t, view, wall, delay, rows):
    q, s, x, m = prepare(d, z, b, t, view, wall, delay, rows)
    y = labels(z, q, s)
    current = region(d, z, b, q, view, delay)
    q.update(age_read=np.full(len(q["r"]), delay), diameter=current["diameter"], offset=current["full"])
    active = current["active"]
    small = active & (q["diameter"] < 2)
    centered = active & (q["offset"] <= 2)
    full = current["coverage"][:, -1] > 0
    masks = dict(
        all=m["all"],
        first=m["first"],
        shown=active,
        single=view[q["u"], q["k"] + delay // 8, q["j"]].sum(1) == 1,
        covered=active & ~full,
        full=full,
        small=small,
        large=active & ~small,
        centered=centered,
        off=active & ~centered,
        small_centered=small & centered,
        small_off=small & ~centered,
        large_centered=active & ~small & centered,
        large_off=active & ~small & ~centered,
        within=active & (current["full"] <= current["radius"]),
        held=m["held"],
        same=m["same"],
        free=m["quiet"],
        stopped=m["stopped"],
        moving=m["continued"],
        low=q["speed"] <= 60,
        near=q["lag"] <= 4,
        middle=(q["lag"] > 4) & (q["lag"] <= 8),
        far=(q["lag"] > 8) & y["shot"],
        fired=y["shot"],
        ct=m["ct"],
        t=m["t"],
        scoped=b["x"][q["u"], b["off"].searchsorted(q["age"] + delay), q["j"], 10] > 0,
    )
    return q, y, x, current, masks


def pool(parts):
    def combine(key):
        return {k: np.concatenate([part[key][k] for part in parts]) for k in parts[0][key]}

    q, y, x, m = [combine(key) for key in range(4)]
    for name in x:
        x[name] = np.c_[x[name], q["age_read"]]
    short = q["lag"] <= 8
    y["shot"] = short
    m["fired"] = short
    for name in ("impact", "any_hit", "fatal", "trade", "repair"):
        y[name] &= short
    m["far"] = np.zeros(len(short), bool)
    m["first"] = np.isin(np.arange(len(short)), first(q["r"], q["now"], np.zeros(len(short)), short | ~short))
    key = q["r"] * 10 + q["j"]
    assert len(np.unique(key[short])) == short.sum()
    assert not (y["impact"] & ~short).any()
    return q, y, x, m


def forecast(x, y, group, cv):
    targets = ["shot", "impact", "hit32", "win", "trade"]
    conditional = ["impact", "any_hit", "fatal"]
    truth = np.column_stack([y[key] for key in targets]).astype(float)
    convert = np.column_stack([y[key] for key in conditional]).astype(float)
    p = {name: np.full_like(truth, np.nan) for name in x}
    c = {name: np.full_like(convert, np.nan) for name in x}
    for a, b in cv:
        tr, te = a[group], b[group]
        fired = tr & y["shot"]
        assert not (tr & te).any() and np.isnan(p["move"][te]).all()
        for name, value in x.items():
            left, right = scale(value, tr, te)
            p[name][te] = expit(right @ logits(left, truth[tr], steps=16))
            left, right = scale(value, fired, te)
            c[name][te] = expit(right @ logits(left, convert[fired], steps=16))
        rate = convert[fired].mean(0)
        if "constant" not in c:
            c["constant"] = np.full_like(convert, np.nan)
        c["constant"][te] = rate
    stage = p["aim"].copy()
    stage[:, 1] = stage[:, 0] * c["aim"][:, 0]
    p["stage"] = stage
    assert all(np.isfinite(v).all() for v in [*p.values(), *c.values()])
    return (p, truth, targets), (c, convert, conditional)


def rates(rows, d, q, y, m, delay):
    for scope, mask in m.items():
        if not mask.any():
            continue
        retained = mask & y["shot"]
        rows.append(
            dict(
                kind="groups",
                scope=scope,
                delay=delay,
                n=mask.sum(),
                rounds=len(np.unique(q["r"][mask])),
                **{key: value[mask].sum() for key, value in y.items()},
                accuracy=y["impact"][retained].mean() if retained.any() else np.nan,
                visible=m["shown"][mask].sum(),
                median=np.median(q["diameter"][mask]),
            )
        )
    for left, right in (
        ("small", "large"),
        ("centered", "off"),
        ("small_centered", "small_off"),
        ("large_centered", "large_off"),
        ("stopped", "moving"),
        ("closing", "away"),
    ):
        use = y["shot"] & (m[left] | m[right])
        if min((m[left] & use).sum(), (m[right] & use).sum()) < 5:
            continue
        g, levels = pd.factorize(d.series.iloc[q["r"][use]])
        n = len(levels)
        draws = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)

        def rate(mask, val, g=g, draws=draws):
            count = np.bincount(g, mask * val)
            mass = np.bincount(g, mask)
            total = draws @ mass
            return count.sum() / mass.sum(), (draws @ count) / np.where(total > 0, total, np.nan)

        for key in ("impact", "fatal", "win"):
            a, ab = rate(m[left][use], y[key][use])
            b, bb = rate(m[right][use], y[key][use])
            low, high = np.nanquantile(ab - bb, [0.025, 0.975])
            rows.append(
                dict(
                    kind="contrast",
                    scope=left,
                    ref=right,
                    target=key,
                    delay=delay,
                    n=(m[left] & use).sum(),
                    comparison=(m[right] & use).sum(),
                    series=n,
                    observed=a,
                    base=b,
                    gain=a - b,
                    low=low,
                    high=high,
                )
            )


def calls(rows, d, q, y, m, delay, p):
    if delay not in (8, "short"):
        return
    for name in ("size", "aim", "stage", "drift"):
        prob = p[name][:, 1]
        for cut in (0.15, 0.25, 0.35):
            ix = first(q["r"], q["now"], prob, prob >= cut)
            if not len(ix):
                continue
            good = ix[y["impact"][ix]]
            rows.append(
                dict(
                    kind="call",
                    delay=delay,
                    model=name,
                    target="impact",
                    cut=cut,
                    n=len(ix),
                    rounds=len(np.unique(q["r"])),
                    pred=prob[ix].mean(),
                    observed=len(good) / len(ix),
                    hits=len(good),
                    miss=len(ix) - len(good),
                    shot=y["shot"][ix].sum(),
                    win=y["win"][ix].sum(),
                    lead=np.median(q["lag"][good]) / 64 if len(good) else np.nan,
                )
            )
            if name != "aim" or cut != 0.25 or delay != 8:
                continue
            for label, condition in dict(hit=y["impact"], miss=y["shot"] & ~y["impact"], silent=~y["shot"]).items():
                a = ix[condition[ix] & m["shown"][ix]]
                if not len(a):
                    continue
                j = a[prob[a].argmax()]
                game = d.iloc[q["r"][j]]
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
                    "apparent",
                    round(float(q["diameter"][j]), 2),
                    "miss_angle",
                    round(float(q["offset"][j]), 2),
                    "shot_at",
                    int(q["lag"][j]) if y["shot"][j] else None,
                    "damage",
                    int(q["future_hit"][j]) if y["hit32"][j] else None,
                    "win",
                    int(y["win"][j]),
                    flush=True,
                )


def evaluate(rows, d, q, y, m, delay, split, predictions):
    tests = [
        ("size", "coverage"),
        ("aim", "size"),
        ("aim", "absolute"),
        ("aim", "flat"),
        ("aim", "stale"),
        ("aim", "rotate"),
        ("aim", "lock"),
        ("aim", "constant"),
        ("stage", "aim"),
        ("relative", "aim"),
        ("drift", "aim"),
        ("drift", "settle"),
        ("drift", "flip"),
        ("drift", "flat"),
        ("drift", "size"),
    ]
    for kind, (p, truth, keys) in zip(("joint", "accuracy"), predictions, strict=True):
        if kind == "joint" and split == "strict":
            calls(rows, d, q, y, m, delay, p)
        print(
            delay,
            split,
            kind,
            {
                name: round(
                    float(
                        ((v[:, keys.index("impact")] - truth[:, keys.index("impact")]) ** 2)[
                            y["shot"] if kind == "accuracy" else m["all"]
                        ].mean()
                    ),
                    5,
                )
                for name, v in p.items()
            },
            flush=True,
        )
        for scope in (
            "all",
            "first",
            "shown",
            "single",
            "same",
            "near",
            "middle",
            "far",
            "small",
            "large",
            "free",
            "full",
            "unscoped",
            "ct",
            "t",
        ):
            if scope != "all" and (split != "strict" or delay not in (8, "short")):
                continue
            mask = m[scope].copy()
            if kind == "accuracy":
                mask &= y["shot"]
            if mask.sum() < 20:
                continue
            ci = bootstrap(d, q["r"][mask])
            for model, ref in tests:
                if model not in p or ref not in p:
                    continue
                if delay == 0 and model == "drift":
                    continue
                if scope != "all" and (model, ref) not in (
                    ("aim", "size"),
                    ("size", "coverage"),
                    ("relative", "aim"),
                    ("drift", "aim"),
                ):
                    continue
                for j, key in enumerate(keys):
                    if (
                        scope != "all" or model == "stage" or (split != "strict" and model != "aim")
                    ) and key != "impact":
                        continue
                    if delay not in (8, "short") and key != "impact":
                        continue
                    if key != "impact" and ref not in ("coverage", "size", "flat", "aim"):
                        continue
                    err = (p[model][mask, j] - truth[mask, j]) ** 2
                    base = (p[ref][mask, j] - truth[mask, j]) ** 2
                    rows.append(
                        dict(
                            kind=kind,
                            delay=delay,
                            split=split,
                            scope=scope,
                            model=model,
                            ref=ref,
                            target=key,
                            n=mask.sum(),
                            rounds=len(np.unique(q["r"][mask])),
                            score=err.mean(),
                            base=base.mean(),
                            pred=p[model][mask, j].mean(),
                            observed=truth[mask, j].mean(),
                            **ci(base - err),
                        )
                    )


def main():
    d, z = load()
    b = read()
    rows = []
    audit(rows, z["raw"])
    view, wall = views(d, z, b)
    t = events(z, b, contacts(d, z, b, view, rows))
    parts = []
    for delay in (0, 8, 16):
        q, y, x, a, m = sample(d, z, b, t, view, wall, delay, rows)
        if delay == 0:
            origin = a
        initial = (t["shot"] > delay) & (t["end"] > delay) & (t["fall"] > delay)
        old = {key: v[initial] for key, v in origin.items()}
        features = designs(q, x, a, old)
        m["closing"] = m["shown"] & (q["closing"] > 1)
        m["away"] = m["shown"] & (q["closing"] < -1)
        m["stable"] = m["shown"] & (abs(q["closing"]) <= 1)
        m["unscoped"] = ~m["scoped"]
        assert all(np.isfinite(v).all() for v in features.values())
        parts.append((q, y, features, m))
    parts.append(pool(parts))
    for delay, (q, y, x, m) in zip((0, 8, 16, "short"), parts, strict=True):
        rates(rows, d, q, y, m, delay)
        group, plan = folds(d, q["r"])
        for split, cv in plan.items():
            use = {
                name: value
                for name, value in x.items()
                if split == "strict"
                or name
                in ("move", "coverage", "size", "aim", "flat", "relative", "absolute", "drift", "settle", "flip")
            }
            if delay == 0:
                use = {name: v for name, v in use.items() if name not in ("drift", "flip", "settle")}
            evaluate(rows, d, q, y, m, delay, split, forecast(use, y, group, cv))
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
