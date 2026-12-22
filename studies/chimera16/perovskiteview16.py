"""Perovskite. Quiet teammates and a second layer of cover.

Development, Chrysoberyl half-second preplant injury clocks. Keep all
living helpers without a discharge or incoming gun HP in the preceding
second and without an estimated rival on screen at injury, +8 or +16
ticks. The original victim may be dead. Use friendly telemetry, public
roster, map geometry and estimated anonymous reports through +32 only.
No rival location, identity, equipment or orientation as inputs.

Primary: delayed unsupported hit, evaluated using per-candidate Brier
on strict held predictions (cover vs open). Require a unique first
incoming gun damage event in ticks 64..320, no own fire,
opposing gun HP either way or death before tick 64 and no OTHER ally
dealing gun HP to that attacker on the damage tick or next 64 ticks.
An attacker killed immediately by that helper can still satisfy the
definition. Early or ambiguous actions never select the test cohort.
Follow-ups stop at round end. Repeated injuries may overlap.

Compare predicted risk using areas exposed to this player but poorly
covered by friendly angles against the same static exposure, own
motion and nearest-ally geometry. Test points are map-only plausible
standing positions around the helper. No projection knows actual
opponent locations. Angles ignore moving doors, smoke and flash other
than estimated current friendly flash. This estimates a potential
support line, not what a person could definitely see or do.

Static adds open probes from the present pose and ally availability to
Chrysoberyl aligned. Open adds own straight movement over 0.5s capped
at 125 units and vetoed by an obstructed eye path. Cover adds the subset
lacking any living teammate with unflashed loaded-item proxy, <=2000
units, clear ray and horizontal cosine >.8 to that point. This is
tested against earlier and rotated friendly yaw, reversed movement and
another eligible helper when present. No actual enemy pose is a probe.

Gated multiplies cover's predicted first-second inactivity by static
conditional probability of a later event. All refits use training-only
episodes. Plain uses static twice, both uses cover twice, minimal
uses the original aligned features twice. Blind, stale and backward
change the initial stage only. Involvement is first own gunfire,
opposing gun damage in either direction or death at ticks 64..320.
Armed (secondary, longer review horizon) requires an actual shot or
opposing gun damage in either direction at ticks 64..512. Duel requires
damage in the latter interval. Each disallows the same early events.
Death and lost require an unsupported hit plus death through +5s or
eventual round loss respectively. All outcomes end at round end.

Strict excludes both teams, event and map. Teams allows the same map.
Maps excludes only the map. Score gains reduce Brier; bootstrap resamples
series with forecasts fixed. First is earliest threshold crossing per
round, highest score breaking ties, with observed positive rate intervals
and median seconds among hits. Same_clock keeps at least two eligible
candidates and compares names on the same gated alerts to nearest,
nearest_other (excluding the choice) and prior designs. Observed reports
the rate minus open forecast. All secondary tests are exploratory.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from apatiteview16 import cosine
from camelliaview16 import first
from cerussiteview16 import design, geometry, labels
from chrysoberylview16 import features, targets
from dahliaview16 import forecast, norm
from foxgloveview16 import matrix
from history16 import OUT, development
from lazuliteview16 import assemble
from pairpaths16 import graph
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene


def sample(d):
    t = assemble(d)
    b, k = np.where(t["ally"])
    x, f, z = design(t, b, k, *geometry(d, t, b, k))
    m, forms = features(t, z, x, f)
    base = m[:, forms["aligned"]]
    # The pre-pause one-second test additionally covers ticks -31..0
    # relative to the injury, for both discharges and incoming gun HP.
    eligible = z["quiet"] & ~t["signal"][b, k, :4][:, :, [0, 3]].any((1, 2))
    _, give, take, side = labels(d, t, b, k)
    y = targets(t, z, give, take, side)
    z = {key: value[eligible] for key, value in z.items()}
    y = {key: value[eligible] for key, value in y.items()}
    return t, z, base[eligible], y


def response(t, z, y):
    b, k = z["b"], z["k"]
    mine = t["order"][b, k]
    raw = np.load(OUT / "popfire-local.npz")["events"]
    hp = raw[
        (raw[:, 5] == 0)
        & (raw[:, 4] == 1)
        & (raw[:, 2] >= 0)
        & (raw[:, 3] >= 0)
        & (raw[:, 2] // 5 != raw[:, 3] // 5)
        & (raw[:, 6] > 0)
    ]

    def stamp(r, j, tick):
        return (r * 10 + j) * 1000000 + tick

    when = stamp(z["r"], mine, z["clock"])
    keys = stamp(hp[:, 0], hp[:, 3], hp[:, 1])
    order = keys.argsort()
    keys = keys[order]
    pos = np.searchsorted(keys, when + 1)
    lag = np.r_[keys, 10**15][pos] - when
    np.testing.assert_array_equal(lag.clip(max=9999), z["incoming"])
    threat = hp[order[pos.clip(max=len(keys) - 1)], 2]
    unambiguous = np.searchsorted(keys, when + lag, side="right") == pos + 1
    # For each candidate answer only count attacks by another ally.
    # Looking up four explicit alternative shooters handles a same-tick
    # answer by the helper and someone else without a tie convention.
    pair = np.sort((hp[:, 0] * 100 + hp[:, 2] * 10 + hp[:, 3]) * 1000000 + hp[:, 1])
    other = mine[:, None] // 5 * 5 + (mine[:, None] + np.arange(1, 5)) % 5
    link = (z["r"][:, None] * 100 + other * 10 + threat[:, None]) * 1000000 + (z["clock"] + lag)[:, None]
    wait = (np.r_[pair, 10**15][np.searchsorted(pair, link)] - link).min(1)
    prior = np.searchsorted(keys, when, side="right") - np.searchsorted(keys, when - 63)
    assert (prior == 0).all()
    fire = raw[(raw[:, 5] == 2) & (raw[:, 4] == 1) & (raw[:, 2] >= 0)]
    items = np.sort(stamp(fire[:, 0], fire[:, 2], fire[:, 1]))
    assert (np.searchsorted(items, when, side="right") == np.searchsorted(items, when - 63)).all()
    # Longer watch window: action or injury by ANY rival. Unlike
    # involvement at 5s, an unrelated death alone cannot earn credit.
    out = np.sort(stamp(hp[:, 0], hp[:, 2], hp[:, 1]))
    outgoing = np.r_[out, 10**15][np.searchsorted(out, when + 1)] - when
    weapon = np.minimum.reduce([z["fire"], lag, outgoing])
    z["weapon"] = weapon
    z["duel"] = np.minimum(lag, outgoing)
    armed = (weapon <= 512) & ~y["early"]
    duel = (np.minimum(lag, outgoing) <= 512) & ~y["early"]
    danger = (lag <= 320) & unambiguous
    delayed = danger & ~y["early"]
    unsupported = delayed & (wait > 64)
    z.update(wait=wait.clip(max=9999))
    return dict(
        armed=armed,
        duel=duel,
        unsupported=unsupported,
        incoming=delayed,
        any_harm=danger,
        first=unsupported & (lag < z["fire"]),
        supported=delayed & (wait <= 64),
        death=unsupported & (z["dt"] <= 320),
        lost=unsupported & ~z["won"],
        involvement=~y["early"] & (z["lag"] <= 320),
        early=y["early"],
    )


def eye(a):
    p = a[..., :3].copy().astype(float)
    p[..., 2] += 64 - 18 * a[..., 11]
    return p


def heading(vec):
    return np.degrees(np.arctan2(vec[..., 1], vec[..., 0]))


def scan(d, t, z):
    # Twenty bearings in fixed map coordinates and three distances.
    # Snap to nav area centers. Discard probes more than 200 units
    # off and duplicates, not neighbors behind static cover.
    b, k = z["b"], z["k"]
    results = {}
    axis = np.arange(20) * np.pi / 10
    direction = np.c_[np.cos(axis), np.sin(axis), np.zeros(20)]
    grid = (direction[:, None] * np.array([350, 800, 1500])[None, :, None]).reshape(60, 3)
    for name, ix in d.iloc[z["r"]].groupby("map").indices.items():
        tree, _ = graph(Path.home() / ".awpy" / "navs" / f"de_{name}.json")
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for ids in np.array_split(ix, 1 + len(ix) // 1500):
            rows = probe(scene, tree, t, z, b[ids], k[ids], grid)
            for key, item in rows.items():
                if key not in results:
                    results[key] = np.empty((len(b), item.shape[1]))
                results[key][ids] = item
        del mesh, scene, tri
    return results


def probe(scene, tree, t, z, b, k, grid):
    n = len(b)
    now = t["now"][b, k]
    then = t["was"][b, k]
    gap, node = tree.query(now[:, None, :3] + grid)
    node = np.sort(np.where(gap <= 200, node, len(tree.data)), axis=1)
    valid = (node < len(tree.data)) & (node != np.roll(node, 1, axis=1))
    target = tree.data[node.clip(max=len(tree.data) - 1)] + [0, 0, 57]
    eye_now = eye(now)
    own = t["now"][b]
    friends = (np.arange(5) != k[:, None]) & t["live"][b, :5]
    pose = eye(own)
    ready = friends & (own[:, :, 8] > 0) & (own[:, :, 9] == 0) & (own[:, :, 14] <= 0)
    origins = eye_now[:, None]

    def rays(u, v):
        u, v = np.broadcast_arrays(u, v)
        return clear(scene, u.reshape(-1, 3), v.reshape(-1, 3)).reshape(u.shape[:-1])

    hit = rays(origins, target) & valid
    row, player = np.where(friends)
    open_ = np.zeros((n, 5, len(grid)), bool)
    open_[row, player] = rays(pose[row, player, None], target[row]) & valid[row]
    rel = target[:, None] - pose[:, :, None]
    angle = heading(rel)
    allowed = ready[:, :, None] & open_ & (norm(rel) <= 2000)

    def watching(yaw):
        return (allowed & (cosine(angle - yaw[:, :, None]) > 0.80)).any(1)

    watch = watching(own[:, :, 3])
    old = watching(t["was"][b, :, 3])
    rotate = watching(own[:, :, 3] + 90)
    delta = now[:, :3] - then[:, :3]
    delta[:, 2] = 0
    scale = delta / np.maximum(norm(delta)[:, None] / 125, 1)

    def project(sign):
        dst = eye_now + sign * scale
        ok = (norm(scale) > 0) & rays(eye_now, dst)
        return np.where(ok[:, None], dst, eye_now)

    future = project(1)
    reverse = project(-1)

    def stats(here, exposed, cover):
        yaw = heading(target - here[:, None])
        facing = cosine(yaw - now[:, 3, None]) > 0.8
        cue_angle = then[:, 3, None] + t["sector"][b, k]
        cue = cosine(yaw[:, :, None] - cue_angle[:, None]) > 0.85
        cue &= t["heard"][b, k, None, :]
        sector = cue.any(2)
        # Normalize counts and preserve presence of rare openings.
        masks = [
            exposed,
            exposed & ~facing,
            exposed & facing,
            exposed & ~hit,
            exposed & ~hit & ~facing,
            exposed & sector,
            exposed & cue[:, :, 0],
            exposed & cue[:, :, 1],
            exposed & ~facing & sector,
        ]
        s = np.stack(masks, axis=2) & ~cover[:, :, None]
        return np.c_[s.sum(1) / 10, s.any(1)]

    walk = rays(future[:, None], target) & valid
    back = rays(reverse[:, None], target) & valid
    bare = np.zeros_like(hit)
    dist = np.where(friends, norm(pose - origins), 10000)
    info = np.c_[
        valid.sum(1) / 20,
        np.exp(-dist.min(1) / 650),
        friends.sum(1) / 4,
        ready.sum(1) / 4,
        (ready & (dist < 650)).sum(1) / 4,
        open_.any(2).sum(1) / 4,
    ]
    return dict(
        layout=info,
        static=stats(eye_now, hit, bare),
        open=stats(future, walk, bare),
        reverse=stats(reverse, back, bare),
        here=stats(eye_now, hit, watch),
        ready=stats(future, walk, allowed.any(1)),
        actual=stats(future, walk, watch),
        old=stats(future, walk, old),
        rotated=stats(future, walk, rotate),
        back=stats(reverse, back, watch),
    )


def timing(d, z, x, f, y):
    """Train the later hazard only among no-action training observations.
    Multiply by the probability of the entire first second staying clear,
    predicted on every held row. Never use realized early states to filter.
    """
    from exactbridge16 import partners

    labels = [l for l in y if l not in ("any_harm", "early")]
    for l in labels:
        assert not (y[l] & y["early"]).any()
    key = d.groupby(["series", "demo"]).ngroup().to_numpy()[z["r"]]
    _, idx, g = np.unique(key, return_index=True, return_inverse=True)
    r = z["r"][idx]
    arena = d["map"].to_numpy()[r]
    groups = [np.flatnonzero((g == i) & ~y["early"]) for i in range(len(idx))]
    targets = np.column_stack([y[l] for l in labels]).astype(float)
    gram = np.stack([x[a].T @ x[a] for a in groups])
    rhs = np.stack([x[a].T @ targets[a] for a in groups])
    for split, p in forecast(d, z, x, f, y):
        folds = (
            [(arena != k, arena == k) for k in np.unique(arena)]
            if split == "maps"
            else list(partners(d, r, 0, "both", split == "strict"))
        )
        post = {}
        for part in ("static", "cover", "base"):
            after = np.zeros_like(targets)
            c = f[part]
            reg = 25 * np.eye(len(c))
            reg[0, 0] = 0
            assert (x[:, c[0]] == 1).all()
            for tr, te in folds:
                w = np.linalg.solve(gram[tr].sum(0)[np.ix_(c, c)] + reg, rhs[tr].sum(0)[c])
                after[te[g]] = (x[te[g]][:, c] @ w).clip(0, 1)
            post[part] = after
        for method, early, late in (
            ("gated", "cover", "static"),
            ("plain", "static", "static"),
            ("both", "cover", "cover"),
            ("stale", "old", "static"),
            ("blind", "open", "static"),
            ("minimal", "base", "base"),
            ("backward", "back", "static"),
        ):
            value = (1 - p[early]["early"][:, None]) * post[late]
            p[method] = dict(zip(labels, value.T, strict=True))
        yield split, p


def alternate(d, t, z, y, p, split, rows):
    # At each chosen pause name an alternative helper on the same side.
    # Only pause-time candidates are eligible for either slot.
    b = z["b"]
    k = z["k"]
    roster = np.full((len(t["r"]), 5), -1)
    roster[b, k] = np.arange(len(b))
    candidates = roster[b]
    distinct = (candidates >= 0) & (candidates != np.arange(len(b))[:, None])
    count = distinct.sum(1)
    nearest = candidates[np.arange(len(b)), np.where(distinct, z["gap"][candidates], np.inf).argmin(1)]
    for label, cut in (("unsupported", 0.25), ("involvement", 0.50), ("armed", 0.60)):
        q = p["gated"][label]
        a = first(z["r"], z["clock"], q, (count > 0) & (q >= cut))
        if len(a) < 25:
            continue
        for ref in ("nearest", "nearest_other", "base", "static", "cover"):
            if ref == "nearest_other":
                alt = nearest[a]
            else:
                score = -z["gap"] if ref == "nearest" else p[ref][label]
                alt = candidates[a, np.where(candidates[a] >= 0, score[candidates[a]], -np.inf).argmax(1)]
            assert (b[a] == b[alt]).all()
            v = y[label]
            rows.append(
                dict(
                    scope="same_clock",
                    split=split,
                    label=label,
                    model="gated",
                    reference=ref,
                    n=len(a),
                    hits=v[a].sum(),
                    alternative=v[alt].sum(),
                    different=(a != alt).sum(),
                    rate=v[a].mean(),
                    pred=q[a].mean(),
                    **bootstrap(d, z["r"][a])(v[a] * 1.0 - v[alt]),
                )
            )


def layout(t, z, base, blocks):
    b, k = z["b"], z["k"]
    n = len(b)
    order = np.full((len(t["r"]), 5), -1)
    order[b, k] = np.arange(n)
    choices = order[b[:, None], (k[:, None] + np.arange(1, 6)) % 5]
    next_ = choices[np.arange(n), (choices >= 0).argmax(1)]
    blocks["other"] = blocks["actual"][next_]
    blocks["base"] = base
    change = blocks["open"][:, 3]
    z["new"] = change > 0
    z["blind"] = blocks["actual"][:, 4] > 0
    z["exposed"] = blocks["open"][:, 0]
    z["uncovered"] = blocks["actual"][:, 0]
    z["watched"] = blocks["actual"][:, 0] < blocks["open"][:, 0]
    z["unattended"] = blocks["actual"][:, 5] > 0
    z["step"] = t["heard"][b, k, 0]
    # Ridge leaves the first, constant column unpenalized.
    seq = "base layout static"
    full = seq + " open"
    variants = dict(
        base="base",
        static=seq,
        open=full,
        reverse=seq + " reverse",
        current=seq + " here",
        ready=full + " ready",
        cover=full + " actual",
        other=full + " other",
        old=full + " old",
        rotated=full + " rotated",
        back=full + " back",
    )
    for key in blocks:
        if key != "base":
            blocks[key] = blocks[key] / 1.75
    return matrix(blocks, variants)


def evaluate(d, t, z, y, p, split, rows):
    n = len(z["b"])
    ci = bootstrap(d, z["r"])
    for label, actual in y.items():
        errors = {model: (q[label] - actual) ** 2 for model, q in p.items() if label in q}
        for model, reference in [
            ("cover", "open"),
            ("cover", "base"),
            ("cover", "current"),
            ("cover", "ready"),
            ("cover", "old"),
            ("cover", "other"),
            ("cover", "rotated"),
            ("cover", "back"),
            ("open", "static"),
            ("open", "reverse"),
            ("static", "base"),
            ("gated", "static"),
            ("gated", "plain"),
            ("gated", "blind"),
            ("gated", "both"),
            ("gated", "stale"),
            ("gated", "minimal"),
            ("gated", "backward"),
        ]:
            if model == "gated":
                if label in ("any_harm", "early"):
                    continue
                if label not in ("unsupported", "involvement", "death", "armed") and reference != "static":
                    continue
            elif label not in ("unsupported", "incoming") and reference not in ("open", "base", "rotated"):
                continue
            if (
                model != "gated"
                and label not in ("unsupported", "incoming")
                and split != "strict"
                and reference != "base"
            ):
                continue
            rows.append(
                dict(
                    scope="score",
                    split=split,
                    label=label,
                    model=model,
                    reference=reference,
                    n=n,
                    hits=actual.sum(),
                    rate=actual.mean(),
                    pred=p[model][label].mean(),
                    loss=errors[model].mean(),
                    **ci(errors[reference] - errors[model]),
                )
            )
    for label, thresholds in dict(
        unsupported=(0.15, 0.20, 0.25),
        incoming=(0.2, 0.3),
        armed=(0.50, 0.60, 0.65),
        duel=(0.35, 0.45),
        involvement=(0.4, 0.5, 0.55),
        death=(0.1, 0.15),
    ).items():
        for model in ("cover", "base", "open", "gated", "static"):
            if split != "strict" and model not in ("cover", "gated"):
                continue
            q = p[model][label]
            for cut in thresholds:
                a = first(z["r"], z["clock"], q, q >= cut)
                if len(a) < 15:
                    continue
                v = y[label][a]
                times = (
                    z[label if label == "duel" else "weapon"]
                    if label in ("armed", "duel")
                    else z["lag"]
                    if label == "involvement"
                    else z["dt"]
                    if label == "death"
                    else z["incoming"]
                )
                h = a[v]
                stats = bootstrap(d, z["r"][a])(v * 1.0)
                rows.append(
                    dict(
                        scope="first",
                        split=split,
                        label=label,
                        model=model,
                        cut=cut,
                        n=len(a),
                        hits=v.sum(),
                        pred=q[a].mean(),
                        rate=v.mean(),
                        median=np.median(times[h]) / 64 if h.size else np.nan,
                        early=y["early"][a].sum(),
                        received=y["incoming"][a].sum(),
                        without=y["unsupported"][a].sum(),
                        armed=y["armed"][a].sum(),
                        duels=y["duel"][a].sum(),
                        fatal=y["death"][a].sum(),
                        lost=y["lost"][a].sum(),
                        **stats,
                    )
                )
                if model == "gated" and split == "strict" and label == "armed" and cut == 0.60:
                    for sub in (y["duel"] & z["step"], ~y["armed"] & ~y["early"] & z["step"]):
                        ids = a[sub[a]]
                        if not len(ids):
                            continue
                        i = ids[q[ids].argmax()]
                        j = z["b"][i]
                        row = d.iloc[z["r"][i]]
                        print(
                            "armed",
                            row.demo,
                            row["round"],
                            t["seconds"][j],
                            "victim/helper",
                            t["j"][j] + 1,
                            t["order"][j, z["k"][i]] + 1,
                            "gated",
                            q[i],
                            "step,gun",
                            z["step"][i],
                            z["noise"][i],
                            "lag,duel,dt,win",
                            z["weapon"][i],
                            z["duel"][i],
                            z["dt"][i],
                            z["won"][i],
                        )
                if model == "gated" and split == "strict" and label == "unsupported" and cut == 0.25:
                    for mask in (y["death"], ~y["incoming"] & ~y["early"], y["supported"]):
                        choices = a[mask[a] & z["new"][a]]
                        if not len(choices):
                            continue
                        i = choices[q[choices].argmax()]
                        j = z["b"][i]
                        row = d.iloc[z["r"][i]]
                        print(
                            row.demo,
                            row["round"],
                            t["seconds"][j],
                            "victim/helper",
                            t["j"][j] + 1,
                            t["order"][j, z["k"][i]] + 1,
                            "base,full",
                            p["base"][label][i],
                            q[i],
                            "uncovered/total",
                            z["uncovered"][i] * 10,
                            z["exposed"][i] * 10,
                            "heard,step",
                            z["noise"][i],
                            z["step"][i],
                            "lag,hit,answer,death,win",
                            z["lag"][i],
                            z["incoming"][i],
                            z["wait"][i],
                            z["dt"][i],
                            z["won"][i],
                        )
    alternate(d, t, z, y, p, split, rows)
    if split != "strict":
        return
    for tag, keep in dict(
        all=np.ones(n, bool),
        gun=z["noise"],
        step=z["step"],
        close=z["gap"] < 800,
        watch=z["watched"],
        turn=z["new"] & (abs(z["turn"]) > 15),
    ).items():
        for role, m in dict(
            all=keep,
            opening=keep & z["new"],
            blind=keep & z["blind"],
            isolated=keep & z["unattended"],
            no_cover=keep & ~z["watched"] & (z["exposed"] > 0),
            cover=keep & z["watched"],
        ).items():
            if m.sum() < 50:
                continue
            v = y["unsupported"][m]
            rows.append(
                dict(
                    scope="observed",
                    split=split,
                    label="unsupported",
                    model=tag,
                    reference=role,
                    n=m.sum(),
                    hits=v.sum(),
                    pred=p["cover"]["unsupported"][m].mean(),
                    rate=v.mean(),
                    received=y["incoming"][m].sum(),
                    fatal=y["death"][m].sum(),
                    early=y["early"][m].sum(),
                    **bootstrap(d, z["r"][m])(v - p["open"]["unsupported"][m]),
                )
            )


def main():
    d = development()[0]
    t, z, base, y = sample(d)
    goals = response(t, z, y)
    print(
        "population",
        len(z["r"]),
        len(np.unique(z["r"])),
        len(np.unique(z["b"])),
        {key: int(v.sum()) for key, v in goals.items()},
        flush=True,
    )
    x, f = layout(t, z, base, scan(d, t, z))
    rows = []
    for split, p in timing(d, z, x, f, goals):
        evaluate(d, t, z, goals, p, split, rows)
    pd.DataFrame(rows).to_csv(OUT / "perovskiteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
