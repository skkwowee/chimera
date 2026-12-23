"""Stolzite. Which player takes the wounded rival's next shot?

Development and spectator analysis only. Keep Wulfenite's nonlethal
preplant single-shooter wounds after 64 ticks without opposing gun
damage to this player. Same victim and shooter both alive at the end
of this tick. Rival refers to that wounded player. They fired in the
last eight ticks or damaged a surviving teammate in the last 32 ticks
(Support). Exclude rivals firing on the wound tick. Multiple contests
can occur per round. Read through this wound tick and forecast only
the rival's next firearm discharge in the following 16 ticks at 64 Hz.

Same means positive opposing gun damage to the shooter on that next
discharge tick, Other means hitting another player. Preserve multi-hits
and score OtherOnly separately. Fatal means the rival gun-kills anyone
on the shooting side then. Measure focal and shooter survival at +32
or round end, plus round win for the shooter's team. Focal means the
most recently wounded living teammate for Support, shooter otherwise.
No realized shot, actual intent or future target identity enters
prospective predictions. A missing hit cannot identify an aimed target.

Pair is Wulfenite Split with aim in yaw and elevation separately,
binary camera and smoke estimates, movement, ammo, equipment, public
state, shot cadence, earlier damage and current health. Inspect all
other living targets from this rival. Count their estimated screens
(Cover). Lane adds the angular separation between the shooter and
additional targets, approximate intersection of target strips and
whether the other player appears closer along this line. Angle adds
rival gaze toward other players, with and without screen checks. Track
adds prior shot, damage and facing history of the closest candidate in
yaw. Controls retain the same geometry with stale or rotated gaze.
Overlap means at least one living alternative's torso-to-eye
vertical interval intersects the shooter's and their horizontal angles
are within the sum of two angular radii of ten units, regardless of
cover. Check radii 5 to 16. These are approximate visual lines. Player models cannot occlude one
another in the map rays. No feature here should be used for player
advice or claims about perception, intent or causal effects.

Direct probabilities via ridge logistic models. Stage multiplies
forecast shot and hit conditional on shot. For OtherOnly multiply
predicted Any by the chance of not hitting the shooter among training
cases with damage. Compare with a model scoring every individual
living candidate's hit given a shot using shared coefficients and
player-specific geometry. Pool estimates Other via the clipped sum
of alternative hit probabilities times forecast shot. Report a
conditional diagnostic on held damaging shots separately. To test
whether pooling helps, compare fitting these same features to only
shooter targets with fitting on every candidate. Both controls remove
the indicator for shooter identity. Standardize with all living training
candidates from firing cases for this contrast. Distinct counts use
round, rival and next discharge tick on cases with a shot. Refit on
each training fold. Strict excludes both teams, tournament and map.
Teams permits map and Maps holds out only map. Positive Brier gains
use 5000 paired whole-series draws at fixed forecasts. Main comparison
Angle against Pair on Other. Several exploratory subgroups. Alerts
use one earliest call per round, highest score on ties. Lead seconds
on correct calls. Absolute replay ticks and one-based team slots.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from pyromorphiteview16 import TriangleMesh, camera, clear, clouds, obscured, rtcore_scene
from scipy.special import expit
from wulfeniteview16 import (
    OUT,
    bearing,
    body,
    bootstrap,
    eye,
    features,
    first,
    folds,
    labels,
    load,
    logits,
    norm,
    sample,
    scale,
    window,
    wrap,
)

FILE = OUT / "stolzitecue.csv"


def events(q, z, truth):
    r, t, v, j, delay = [q[k] for k in ("r", "t", "v", "j", "rival")]
    a, e = window(z["raw"], r, t - 33, 49)
    _, at, s, b, g, k, h = e.T
    dt = at - t[a]
    gun = (g == 1) & (s >= 0) & (s // 5 != b // 5) & (b >= 0)
    reply = (s == v[a]) & gun
    damage = (k == 0) & (h > 0)
    next_shot = reply & (dt == delay[a]) & (dt > 0)
    future = next_shot & damage
    hits = np.zeros((len(r), 10), bool)
    hits[a[future], b[future]] = True
    own = hits[np.arange(len(r)), j]
    np.testing.assert_array_equal(own, truth["r_hit"])
    other = hits.sum(1) > own.astype(int)
    fatal = np.bincount(a[next_shot & (k == 1)], minlength=len(r)) > 0
    assert (fatal <= hits.any(1)).all()
    target = dict(
        shot=truth["r_shot"],
        same=own,
        other=other,
        other_only=other & ~own,
        multiple=hits.sum(1) > 1,
        any=hits.any(1),
        fatal=fatal,
        shooter_safe=truth["shooter_safe"],
        safe=truth["safe"],
        win=truth["win"],
    )
    history = (dt < 0) & (dt >= -32)

    def recent(mask, who):
        out = np.full_like(hits, 40, dtype=int)
        use = mask & history
        np.minimum.at(out, (a[use], who[use]), -dt[use])
        return out

    prior = recent(reply & damage, b)
    attack = recent(gun & (b == v[a]) & damage, s)
    shoot = recent((s >= 0) & (g == 1) & (k == 2), s)
    return target, hits, prior, shoot, attack


def rays(d, z, q, x, alive):
    r, t, v = [q[k] for k in ("r", "t", "v")]
    frame = d.iloc[r].reset_index(drop=True)
    frame["seconds"] = (t - z["start"][r]) / 64
    smokes = clouds(frame)
    raw = np.zeros((len(r), 10, 10), bool)
    for name, sub in frame.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        anchor, slot = np.nonzero(alive[sub])
        a = sub[anchor]
        start = eye(x[a, v[a]])
        stop = body(x[a, slot])
        raw[a, v[a], slot] = (clear(scene, start, stop) | clear(scene, start, eye(x[a, slot]))) & ~obscured(
            smokes, a, start, stop
        )
        del mesh, scene, tri
    return camera(x, raw)[np.arange(len(r)), v]


def context(d, z, q, x, old, pair, prior, shoot, attack):
    j, v = q["j"], q["v"]
    a = np.arange(len(j))
    actor = x[a, v]
    alive = (x[:, :, 5] > 0) & (np.arange(10)[None, :] // 5 == j[:, None] // 5)
    other = alive & (np.arange(10)[None, :] != j[:, None])
    screen = rays(d, z, q, x, alive)
    shown = screen & other
    line = body(x) - eye(actor)[:, None, :]
    top = eye(x) - eye(actor)[:, None, :]
    dist = norm(line)
    center = bearing(line)
    width = np.rad2deg(np.arctan2(10, dist))
    horiz = abs(wrap(center - center[a, j, None]))

    def elev(ray):
        return np.rad2deg(np.arctan2(ray[:, :, 2], norm(ray[:, :, :2])))

    high = elev(top)
    low = elev(line)
    overlap = (horiz <= width + width[a, j, None]) & (low <= high[a, j, None]) & (high >= low[a, j, None])
    for radius in (5, 8, 10, 12, 16):
        half = np.rad2deg(np.arctan2(radius, dist))
        candidate = (horiz <= half + half[a, j, None]) & (low <= high[a, j, None]) & (high >= low[a, j, None])
        q["radius" + str(radius)] = (candidate & other).any(1)
    closer = dist < dist[a, j, None]
    q["front"] = (other & closer & overlap).any(1)
    q["rear"] = (other & ~closer & overlap).any(1)
    rival = screen[a, j]

    def near(values, mask, cap=20):
        return np.where(mask, values, cap).min(1).clip(max=cap)

    cover = np.c_[pair, shown.any(1), shown.sum(1), shown.any(1) & rival]
    lane = np.c_[
        cover,
        near(horiz, other),
        near(horiz, shown),
        near(horiz, shown) <= 3,
        (overlap & shown).any(1),
        (overlap & other).any(1),
        (overlap & closer & shown).any(1),
        (overlap & closer & other).any(1),
    ]
    current = abs(wrap(center - actor[:, 3, None]))
    past = abs(wrap(center - old[a, v, 3, None]))
    q.update(
        screen=shown.any(1),
        overlap=(overlap & other).any(1),
        near=near(horiz, shown) <= 3,
        conflict=near(current, shown) <= 2,
        other_yaw=near(current, other, 180),
        other_screen_yaw=near(current, shown, 180),
        other_slot=np.where(other, current, 999).argmin(1),
    )

    def angles(yaw, pitch):
        error = abs(wrap(center - yaw[:, None]))
        vertical = np.maximum(np.maximum(low + pitch[:, None], -pitch[:, None] - high), 0)
        out = [lane]
        for mask in (other, shown):
            gap = near(error, mask)
            best = np.where(mask, error, np.inf).argmin(1)
            best_v = np.where(mask.any(1), vertical[a, best].clip(max=15), 15)
            offset = gap - current[a, j].clip(max=20)
            out.extend(
                [
                    gap,
                    np.exp(-gap),
                    gap <= 2,
                    gap <= 5,
                    (gap <= 2) & (best_v <= 4),
                    offset < 0,
                    offset.clip(-5, 5),
                    best_v,
                ]
            )
        return np.column_stack(out)

    angle = angles(actor[:, 3], actor[:, 4])
    stale = angles(old[a, v, 3], old[a, v, 4])
    rotate = angles(actor[:, 3] + 8, actor[:, 4])
    best = q["other_slot"]
    exists = other.any(1)
    history = (
        np.c_[
            prior[a, best],
            prior[a, best] <= 8,
            shoot[a, best],
            shoot[a, best] <= 8,
            attack[a, best],
            x[a, best, 5],
            x[a, best, 5] <= 30,
            past[a, best].clip(max=20),
            past[a, best] <= 2,
        ]
        * exists[:, None]
    )
    track = np.c_[angle, history]
    heads = dict(pair=pair, cover=cover, lane=lane, angle=angle, track=track, stale=stale, rotate=rotate)
    u, k = np.nonzero(alive)
    error = current[u, k]
    upper = (-actor[u, 4] - high[u, k]).clip(0, 15)
    lower = (low[u, k] + actor[u, 4]).clip(0, 15)
    delta = error / width[u, k].clip(min=0.25)
    pooled = np.c_[
        pair[u, :5],
        actor[u, 5:12],
        actor[u, 14],
        x[u, k, 5:12],
        q["support"][u],
        screen[u, k],
        np.log1p(dist[u, k]),
        error.clip(max=20),
        error.clip(max=4),
        error <= 1,
        error <= 2,
        error <= 5,
        np.exp(-error),
        delta.clip(max=4),
        delta < 1,
        lower,
        upper,
        lower > 3,
        upper > 1,
        past[u, k].clip(max=15),
        prior[u, k],
        prior[u, k] <= 8,
        shoot[u, k],
        shoot[u, k] <= 8,
        attack[u, k],
        q["age"][u].clip(max=16),
        q["valid"][u],
        q["early"][u],
        k == j[u],
    ]
    return heads, (u, k, pooled)


def refit(models, pooled, q, y, hits, group, cv, strict):
    names = list(y)
    Y = np.column_stack([y[k] for k in names]).astype(float)
    forecasts = {}
    u, k, shared = pooled
    assert hits.sum() == hits[u, k].sum()
    for name, matrix in models.items():
        if not strict and name not in ("pair", "lane", "angle", "track"):
            continue
        columns = list(names)
        if name in ("pair", "angle", "track"):
            columns.extend(["stage_any", "stage_other_only", "stage_same", "assign", "stage_other"])
        if name == "angle":
            columns.extend(["pool_same", "pool_other", "anon_same", "anon_other", "solo_same", "solo_other"])
        out = {key: np.full(len(Y), np.nan) for key in columns}
        for tr, te in cv:
            train, test = tr[group], te[group]
            assert not (train & test).any() and np.isnan(out["shot"][test]).all()
            left, right = scale(matrix, train, test)
            values = expit(right @ logits(left, Y[train], steps=14))
            for key, pred in zip(names, values.T, strict=True):
                out[key][test] = pred
            if "stage_any" not in columns:
                continue
            firing = train & y["shot"]
            indices = [names.index(key) for key in ("any", "other", "same")]
            beta = logits(left[y["shot"][train]], Y[firing][:, indices], steps=14)
            p_any, p_other, p_same = expit(right @ beta).T * out["shot"][test]
            out["stage_any"][test] = p_any
            out["stage_other"][test] = p_other
            out["stage_same"][test] = p_same
            beta = logits(left[y["any"][train]], y["other_only"][train & y["any"], None].astype(float), steps=14)
            conditional = expit(right @ beta)[:, 0]
            out["assign"][test] = conditional
            out["stage_other_only"][test] = p_any * conditional
            if name == "angle":
                l, r = scale(shared, firing[u], test[u])
                is_shooter = k == q["j"][u]
                np.testing.assert_array_equal(shared[:, -1], is_shooter)
                for strategy in ("pool", "anon", "solo"):
                    subset = is_shooter[firing[u]] if strategy == "solo" else np.ones(len(l), bool)
                    ncol = l.shape[1] - int(strategy != "pool")
                    beta = logits(l[subset, :ncol], hits[u, k][firing[u], None][subset].astype(float), steps=14)
                    probability = np.zeros_like(hits, dtype=float)
                    probability[u[test[u]], k[test[u]]] = expit(r[:, :ncol] @ beta)[:, 0]
                    same = probability[np.arange(len(Y)), q["j"]]
                    out[strategy + "_same"][test] = out["shot"][test] * same[test]
                    out[strategy + "_other"][test] = out["shot"][test] * (probability.sum(1) - same)[test].clip(0, 1)
        assert all(np.isfinite(val).all() for val in out.values())
        forecasts[name] = out
    return forecasts


def scopes(q, y):
    r, t = q["r"], q["t"]
    each = np.ones(len(r), bool)
    once = first(r, t, np.zeros(len(r)), each)
    out = dict(
        all=each,
        first=np.isin(np.arange(len(r)), once),
        support=q["support"],
        single=~q["support"],
        damage=y["any"],
        no_overlap=~q["overlap"],
        fresh=q["fresh"] & q["support"],
        crossfire=q["conflict"] & q["support"],
    )
    out.update(
        {
            key: q[key]
            for key in (
                "screen",
                "conflict",
                "near",
                "overlap",
                "front",
                "rear",
                "radius5",
                "radius8",
                "radius10",
                "radius12",
                "radius16",
            )
        }
    )
    return out


def assess(rows, d, q, y, probs, split, scopes):
    contrasts = [
        ("angle", "pair"),
        ("angle", "lane"),
        ("angle", "rotate"),
        ("angle", "stale"),
        ("lane", "cover"),
        ("lane", "pair"),
        ("cover", "pair"),
        ("track", "angle"),
        ("track", "pair"),
    ]
    for scope in ("all", "first", "support", "single", "overlap", "conflict", "screen", "damage"):
        if split != "strict" and scope != "all":
            continue
        mask = scopes[scope]
        ci = bootstrap(d, q["r"][mask])

        def score(model, ref, key, head=None, base=None, mask=mask, ci=ci, scope=scope):
            if model not in probs or ref not in probs:
                return
            head = head or key
            base = base or key
            label = y[key][mask]
            new = probs[model][head][mask]
            old = probs[ref][base][mask]
            loss = (new - label) ** 2
            baseline = (old - label) ** 2
            rows.append(
                dict(
                    kind="score",
                    scope=scope,
                    split=split,
                    target=key,
                    model=model,
                    ref=ref,
                    head=head,
                    comparison=base,
                    n=mask.sum(),
                    observed=label.mean(),
                    pred=new.mean(),
                    score=loss.mean(),
                    base=baseline.mean(),
                    **ci(baseline - loss),
                )
            )

        if scope == "damage":
            for model, ref in (("angle", "pair"), ("track", "pair"), ("track", "angle")):
                score(model, ref, "other_only", "assign", "assign")
            continue
        for model, ref in contrasts:
            if scope != "all" and (model, ref) not in (("angle", "pair"), ("track", "pair"), ("angle", "lane")):
                continue
            keys = list(y) if scope == "all" else ["other", "other_only", "same", "any", "safe", "win"]
            for key in keys:
                score(model, ref, key)
        for key in ("other", "other_only", "same", "any"):
            score("angle", "angle", key, "stage_" + key)
            score("angle", "pair", key, "stage_" + key, "stage_" + key)
            if key in ("other", "same"):
                score("angle", "angle", key, "pool_" + key)
                score("angle", "pair", key, "pool_" + key)
                score("angle", "pair", key, "pool_" + key, "stage_" + key)
                score("angle", "angle", key, "anon_" + key, "solo_" + key)
                score("angle", "angle", key, "pool_" + key, "anon_" + key)
    for key in ("other", "same", "win"):
        print(
            split,
            key,
            {name: round(float(((p[key] - y[key]) ** 2).mean()), 6) for name, p in probs.items()},
            flush=True,
        )


def calls(rows, d, q, y, p, hits):
    r, t = q["r"], q["t"]
    for model, head in (
        ("pair", "other"),
        ("angle", "other"),
        ("track", "other"),
        ("angle", "pool_other"),
        ("angle", "stage_other"),
        ("angle", "multiple"),
    ):
        key = "multiple" if head == "multiple" else "other"
        for cut in (0.02, 0.05, 0.1) if key == "multiple" else (0.1, 0.25, 0.4, 0.5):
            prob = p[model][head]
            ids = first(r, t, prob, prob >= cut)
            if not len(ids):
                continue
            ok = ids[y[key][ids]]
            rows.append(
                dict(
                    kind="call",
                    scope="all",
                    model=model,
                    target=key,
                    head=head,
                    cut=cut,
                    n=len(ids),
                    hits=len(ok),
                    miss=len(ids) - len(ok),
                    observed=len(ok) / len(ids),
                    pred=prob[ids].mean(),
                    lead=np.median(q["rival"][ok]) / 64 if len(ok) else np.nan,
                    rounds=len(np.unique(r)),
                )
            )
    for tag, mask in dict(
        other=y["other_only"],
        false_alarm=~y["other"] & y["same"],
        double=y["multiple"],
        support=q["support"] & y["other_only"],
    ).items():
        candidates = np.flatnonzero(mask)
        h = candidates[p["angle"]["other"][candidates].argmax()]
        game = d.iloc[r[h]]
        print(
            tag,
            game.pair,
            game["map"],
            game["round"],
            t[h],
            "shooter",
            "CT" if q["j"][h] >= 5 else "T",
            q["j"][h] % 5 + 1,
            "rival",
            q["v"][h] % 5 + 1,
            "damaged",
            np.flatnonzero(hits[h]) % 5 + 1,
            "old",
            round(p["pair"]["other"][h].item(), 3),
            "new",
            round(p["angle"]["other"][h].item(), 3),
            {k: round(q[k][h].item(), 3) for k in ("rival", "ryaw", "other_yaw", "overlap", "front", "support")},
            {k: int(y[k][h]) for k in ("fatal", "win")},
            flush=True,
        )


def main():
    d, z = load()
    rows = []
    q, truth, cycle, x, prior, old = sample(rows, d, z)
    labels(q, z, truth)
    pair = features(d, z, q, cycle, x, prior, old)["split"]
    y, hits, history, shoot, attack = events(q, z, truth)
    models, pooled = context(d, z, q, x, old, pair, history, shoot, attack)
    groups = scopes(q, y)

    def distinct(mask):
        data = np.c_[q["r"], q["v"], q["t"] + q["rival"]]
        return len(np.unique(data[mask & y["shot"]], axis=0))

    for key, mask in groups.items():
        rows.append(
            dict(
                kind="counts",
                scope=key,
                n=mask.sum(),
                distinct_shots=distinct(mask),
                distinct_multiple=distinct(mask & y["multiple"]),
                distinct_other=distinct(mask & y["other"]),
                rounds=len(np.unique(q["r"][mask])),
                series=d.series.iloc[q["r"][mask]].nunique(),
                **{name: v[mask].sum() for name, v in y.items()},
            )
        )
    print(rows[2], flush=True)
    group, plan = folds(d, q["r"])
    for split, cv in plan.items():
        p = refit(models, pooled, q, y, hits, group, cv, split == "strict")
        assess(rows, d, q, y, p, split, groups)
        if split == "strict":
            calls(rows, d, q, y, p, hits)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
