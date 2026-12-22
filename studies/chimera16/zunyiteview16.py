"""Zunyite. Calibrate a named eight-second watch after fresh injury.

Perovskite's quiet helper risk set, 32 ticks after an injury, 64 Hz.
Neither gunfire nor incoming firearm HP in the previous second and no
estimated opponent on screen at injury, +8 or +16. Public roster and
friendly telemetry including estimated anonymous cues, map geometry only.
All cached data from development, no latent opponent information in inputs.

Primary: Brier of the first Perovskite gated alert >= .60 per round,
fixed names and clocks. Compare raw vs training-only calibration on the
same alert rule. Four series-grouped inner folds reproduce early and late
fits within each outer train set. Use a regularized offset in log odds
on those inner first calls. Held forecasts never train a calibrator.
Strict excludes both teams, event and map; teams allows the map, maps
excludes the map alone. 5000 paired series bootstrap draws at fixed fits.

Armed requires own shot or opposing gun damage in either direction by
eight seconds, with no such event or death in the first 63 ticks.
Duel requires opposing gun HP. Positive additionally requires dealing
gun HP first and surviving to eight seconds or round end. Negative
requires incoming HP first and death by the same horizon (any cause).
The rest of armed is mixed including ties, no HP, and conflicting
direction and survival. Positive/negative are outcomes, not prescriptions.
Overlapping injuries are possible. Secondary analyses are exploratory.
These are gun-damage directions against any opponent. The recipient of
the initial injury can already be dead. Anonymous bearing and screen
features are replay estimates and do not establish actual perception.

Raw multiplies probability of zero early action by a later outcome
prediction conditional on that quiet period, with projected followed by
static Perovskite geometry. Plain uses static twice. Economy adds friendly
equipment, health, proximity to friends firing or gaining an estimated
screen and relative ranks. Motion adds approach and turn changes weighted
by those reports and shared cue estimates. Wrong substitutes a nearby
friend's turn and movement, stale the previous half-second change.
These controls keep report identities and current layout. Cal fits the
armed offset using earliest >=.60 calls only, global uses all inner rows.
They adjust the total event mass. Other class proportions are preserved.

Prior, compact, factor, reaction and shrunk retain identical raw armed
probabilities. They redistribute mass among good, bad and mixed with
regressions trained only within armed training rows. Prior uses overall
training proportions, compact uses current health, equipment, readiness,
clock and public roster, status only clock and roster context, health adds
health and armor, neighbor substitutes nearest living teammate resources
with self fallback. Factor uses the static map design. Reaction adds
motion, shrunk increases its ridge penalty tenfold. Category Brier sums
squared errors for positive, negative, mixed and no timely involvement.

Fixed evaluates the raw .60 calls unchanged. All evaluates every helper.
Reports, new and steps are subpopulation alert checks. First and role
choose earliest threshold crossing per round then highest score on ties.
Median seconds to first qualifying action (role: first opposing gun HP)
only among hits. Watch partitions fixed calls by the sign and magnitude
of predicted positive minus negative. Rates there are differences between
positive and negative frequencies. Resolved is a retrospective direction
check selecting the two clear outcomes only, never used for forecasting.
Intervals in frequency rows refer to observed rates. Positive gains in
Brier rows mean lower error.
"""

import numpy as np
import pandas as pd
from apatiteview16 import cosine, wrap
from camelliaview16 import first
from dahliaview16 import norm
from exactbridge16 import partners
from history16 import OUT, development
from perovskiteview16 import layout, response, sample, scan
from rotateroute16 import bootstrap
from scipy.special import expit, logit


def goals(t, z, y):
    g = response(t, z, y)
    b, k = z["b"], z["k"]
    ev = np.load(OUT / "popfire-local.npz")["events"]
    hp = ev[
        (ev[:, 5] == 0)
        & (ev[:, 4] == 1)
        & (ev[:, 2] >= 0)
        & (ev[:, 3] >= 0)
        & (ev[:, 2] // 5 != ev[:, 3] // 5)
        & (ev[:, 6] > 0)
    ]
    person = t["order"][b, k]
    key = np.sort((hp[:, 0] * 10 + hp[:, 2]) * 1000000 + hp[:, 1])
    pos = (z["r"] * 10 + person) * 1000000 + z["clock"]
    out = (np.r_[key, 10**15][np.searchsorted(key, pos + 1)] - pos).clip(max=9999)
    z["outgoing"] = out
    assert np.array_equal(np.minimum(out, z["incoming"]).clip(max=9999), z["duel"].clip(max=9999))
    active = g["armed"]
    good = g["duel"] & (out < z["incoming"]) & (z["dt"] > 512)
    bad = g["duel"] & (out > z["incoming"]) & (z["dt"] <= 512)
    assert not ((good | bad) & ~active).any()
    return dict(
        armed=active, duel=g["duel"], positive=good, negative=bad, mixed=active & ~(good | bad), early=g["early"]
    )


def add_motion(t, z, x, forms):
    b, k = z["b"], z["k"]
    n = len(b)
    row = np.arange(n)
    friend = t["live"][b, :5] & (k[:, None] != np.arange(5))
    pose = t["now"][b]
    at = t["was"][b]
    old = t["old"][b]
    proximity = norm(pose[:, :, :3] - pose[row, k, None, :3])
    peer = np.where(friend, proximity, np.inf).argmin(1)
    any_ = friend.any(1)
    peer = np.where(any_, peer, k)
    actor = t["active"][b, :, 0]
    view = t["sight"][b, :].transpose(0, 2, 1)
    newly = view[:, :, 4:].any(2) & ~view[:, :, 3]
    reported = t["heard"][b]

    def rank(v):
        return (friend & (v < v[row, k, None])).sum(1) / 4

    dist = norm(t["origin"][b, None, :] - pose[:, :, :3])
    ready = (pose[:, :, 8] > 0) & (pose[:, :, 9] == 0) & (pose[:, :, 14] <= 0)
    healthy = pose[:, :, 5] / 100
    price = pose[:, :, 7] / 5000
    close = np.exp(-proximity / 600) * friend
    state = np.c_[
        t["seconds"][b] > 70,
        t["seconds"][b] > 90,
        friend.sum(1) / 4,
        (healthy * friend).sum(1) / 4,
        (price * friend).sum(1) / 4,
        (ready * friend).sum(1) / 4,
        rank(dist),
        rank(healthy),
        rank(price),
        close.sum(1) / 3,
        (actor * close).sum(1),
        (newly * close).sum(1),
        (view[:, :, 3] * close).sum(1),
        actor[row, peer] & any_,
        newly[row, peer] & any_,
        reported[row, peer] * any_[:, None],
    ]

    # Score own movement towards the teammate who appears to have
    # seen or fired. False controls preserve distances at the pause.
    def features(delta, turn, role):
        direction = pose[:, :, :2] - pose[row, k, None, :2]
        unit = direction / norm(direction).clip(min=1)[:, :, None]
        advance = (delta[row, role, None] * unit).sum(2) / 125
        approach = ((delta[row, role, None] - delta) * unit).sum(2) / 125
        bearing = np.rad2deg(np.arctan2(direction[:, :, 1], direction[:, :, 0]))
        start = at[row, k, 3]
        face = cosine(bearing - start[:, None] - turn[row, role, None])
        change = face - cosine(bearing - start[:, None])
        common = cosine((at[:, :, 3] + turn) - (start + turn[row, role])[:, None])
        driven = actor | newly
        same = reported & reported[row, k, None]
        measures = []
        for mask in (friend, driven & friend, same.any(2) & friend):
            strength = close * mask
            for a in (advance, approach, face, change, common):
                measures.append((strength * a).sum(1))
        # Own partner cohesion relative to anonymous report.
        theta = at[row, k, 3, None] + t["sector"][b, k]
        own = delta[row, role]
        forward = np.rad2deg(np.arctan2(own[:, 1], own[:, 0]))
        toward = cosine(theta - forward[:, None]) * reported[row, k] * norm(own)[:, None] / 125
        aligned = cosine(theta - (at[row, peer, 3] + turn[row, peer])[:, None]) * reported[row, k] * any_[:, None]
        return np.c_[np.column_stack(measures), toward, aligned]

    delta = pose[:, :, :2] - at[:, :, :2]
    turn = wrap(pose[:, :, 3] - at[:, :, 3])
    # Compact conditional control: health, item and numerical/clock
    # context, no geometry or acoustic response.
    live = t["live"][b].reshape(n, 2, 5).sum(2)
    me = pose[row, k]
    resources = np.c_[
        np.ones(n),
        me[:, 5] / 100,
        me[:, 5] <= 35,
        me[:, 5] < 80,
        me[:, 6] / 100,
        me[:, 7] / 5000,
        ready[row, k],
        me[:, 10],
        me[:, 14] > 0,
        t["seconds"][b] / 100,
        t["j"][b] < 5,
        live / 5,
        live == 1,
        t["present"][b],
        t["fatal"][b],
        rank(healthy),
        rank(price),
    ]
    blocks = [
        state,
        features(delta, turn, k),
        features(delta, turn, peer),
        features(at[:, :, :2] - old[:, :, :2], wrap(at[:, :, 3] - old[:, :, 3]), k),
    ]
    start = x.shape[1]
    indexes = []
    for a in blocks:
        indexes.append(np.arange(start, start + a.shape[1]))
        start += a.shape[1]
    z.update(moving=norm(delta[row, k]) >= 50, partner=peer, report=(friend & (actor | newly)).any(1), mate=any_)
    sets = {name: np.r_[forms[family], indexes[0]] for name, family in (("early", "cover"), ("late", "static"))}
    for label, i in (("joint", 1), ("swapped", 2), ("prior", 3)):
        for key in ("early", "late"):
            sets[label + key] = np.r_[sets[key], indexes[i]]
    x = np.column_stack([x, *[v / 1.5 for v in blocks]])
    assert np.isfinite(x).all()
    sets["resources"] = np.arange(x.shape[1], x.shape[1] + resources.shape[1])
    assert resources.shape[1] == 19
    sets["status"] = sets["resources"][[0, 8, 9, 10, 11, 12, 13, 14, 15, 16]]
    sets["health"] = sets["resources"][[0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]]
    # Keep clock and roster fixed, substitute nearest living ally's
    # health, readiness and economy, with self fallback.
    proxy = resources.copy()
    other = pose[row, peer]
    proxy[:, 1:8] = np.c_[
        other[:, 5] / 100,
        other[:, 5] <= 35,
        other[:, 5] < 80,
        other[:, 6] / 100,
        other[:, 7] / 5000,
        ready[row, peer],
        other[:, 10],
    ]
    peers = t["live"][b, :5] & (np.arange(5) != peer[:, None])
    proxy[:, 17:] = np.c_[
        (peers & (healthy < healthy[row, peer, None])).sum(1) / 4, (peers & (price < price[row, peer, None])).sum(1) / 4
    ]
    start = x.shape[1] + resources.shape[1]
    sets["neighbor"] = np.arange(start, start + proxy.shape[1])
    return np.c_[x, resources, proxy], dict(forms, **sets)


def fit_offset(true, q):
    values = logit(q.clip(0.001, 0.999))
    shift = 0.0
    for _ in range(8):
        fitted = expit(values + shift)
        shift += ((true - fitted).sum() - 10 * shift) / ((fitted * (1 - fitted)).sum() + 10)
    return shift


def estimate(d, z, x, forms, y):
    # Series/demos are atomic for the sufficient statistics.
    cls = ["armed", "duel", "positive", "negative", "mixed"]
    target = np.column_stack([y[key] for key in cls]).astype(float)
    groups = d.groupby(["series", "demo"]).ngroup().to_numpy()[z["r"]]
    _, ix, g = np.unique(groups, return_index=True, return_inverse=True)
    r = z["r"][ix]
    arena = d["map"].to_numpy()[r]
    series = d.series.to_numpy()[r]
    inner = pd.factorize(series)[0] % 4
    # Only columns used by actual models. The Gram for early-negative
    # rows is a subset of the full design.
    setups = dict(
        raw=("cover", "static"),
        plain=("static", "static"),
        economy=("early", "late"),
        motion=("jointearly", "jointlate"),
        wrong=("swappedearly", "swappedlate"),
        stale=("priorearly", "priorlate"),
    )
    use = np.unique(
        np.concatenate(
            [forms[name] for pair in [*setups.values(), ("resources", "neighbor", "status", "health")] for name in pair]
        )
    )
    x = x[:, use].copy(order="C")
    indexes = {
        name: np.searchsorted(use, forms[name])
        for pair in [*setups.values(), ("resources", "neighbor", "status", "health")]
        for name in pair
    }
    members = [np.flatnonzero(g == j) for j in range(len(ix))]
    early = y["early"]
    gram = np.stack([x[a].T @ x[a] for a in members])
    censor = [a[early[a]] for a in members]
    blocked = np.stack([x[a].T @ x[a] for a in censor])
    rhs = np.stack([x[a].T @ target[a] for a in members])
    involved = [a[y["armed"][a]] for a in members]
    contact = np.stack([x[a].T @ x[a] for a in involved])
    # Intercept is the first column in every model.
    const = indexes["static"][0]
    assert np.all(x[:, const] == 1)

    def products(train):
        return gram[train].sum(0), blocked[train].sum(0), rhs[train].sum(0)

    def predict(parts, test, key):
        all_, negative, labels = parts
        ci, cj = [indexes[name] for name in setups[key]]

        def w(matrix, c, b):
            q = matrix[np.ix_(c, c)] + 25 * np.eye(len(c))
            q[0, 0] -= 25
            return np.linalg.solve(q, b[c])

        before = (x[np.ix_(test, ci)] @ w(all_, ci, negative[:, const])).clip(0, 1)
        after = (x[np.ix_(test, cj)] @ w(all_ - negative, cj, labels)).clip(0, 1)
        q = (1 - before[:, None]) * after
        # A coherent partition into positive, negative and mixed.
        cat = q[:, 2:].clip(min=1e-5)
        q[:, 2:] = cat * q[:, 0, None] / cat.sum(1)[:, None]
        q[:, 1] = np.minimum(q[:, 0], np.maximum(q[:, 1], q[:, 2] + q[:, 3]))
        return q

    for split in ("strict", "teams", "maps"):
        folds = (
            [(arena != a, arena == a) for a in np.unique(arena)]
            if split == "maps"
            else list(partners(d, r, 0, "both", split == "strict"))
        )
        out = {
            name: np.zeros_like(target)
            for name in [
                *setups,
                "cal",
                "global",
                "prior",
                "factor",
                "compact",
                "reaction",
                "shrunk",
                "neighbor",
                "status",
                "health",
            ]
        }
        for train, test in folds:
            parts = products(train)
            ids = np.flatnonzero(test[g])
            for name in setups:
                out[name][ids] = predict(parts, ids, name)
            # Hold armed mass fixed. Model conditional duel and
            # successful and adverse outcomes on training armed actors.
            cov = contact[train].sum(0)
            for name, context, l2 in (
                ("prior", "resources", 0),
                ("compact", "resources", 25),
                ("status", "status", 25),
                ("neighbor", "neighbor", 25),
                ("health", "health", 25),
                ("factor", "static", 25),
                ("reaction", "jointlate", 25),
                ("shrunk", "jointlate", 250),
            ):
                c = indexes[context]
                if name == "prior":
                    c = c[:1]
                assert np.all(x[:, c[0]] == 1)
                reg = l2 * np.eye(len(c))
                reg[0, 0] = 0
                weights = np.linalg.solve(cov[np.ix_(c, c)] + reg, parts[2][c])
                val = (x[np.ix_(ids, c)] @ weights).clip(0.0, 1.0)
                probs = val[:, 2:].clip(min=1e-5)
                val[:, 2:] = probs / probs.sum(1)[:, None]
                val[:, 0] = 1
                val[:, 1] = np.maximum(val[:, 1], val[:, 2] + val[:, 3]).clip(0, 1)
                out[name][ids] = val * out["raw"][ids, :1]
            train_rows = np.flatnonzero(train[g])
            q = np.zeros(len(g))
            for a in range(4):
                valid = train & (inner == a)
                if not valid.any():
                    continue
                fold = np.flatnonzero(valid[g])
                sub = tuple(v - w for v, w in zip(parts, products(valid), strict=True))
                q[fold] = predict(sub, fold, "raw")[:, 0]
            candidates = first(z["r"], z["clock"], q, (q >= 0.6) & train[g])
            raw = out["raw"][ids]
            for key, rows in (("cal", candidates), ("global", train_rows)):
                offset = fit_offset(y["armed"][rows], q[rows])
                new = expit(logit(raw[:, 0].clip(0.001, 0.999)) + offset)
                out[key][ids] = raw * (new / raw[:, 0].clip(min=0.000001))[:, None]
        yield split, {key: dict(zip(cls, val.T, strict=True)) for key, val in out.items()}


def cuts(z, v, mask=None, cut=0.6):
    return first(z["r"], z["clock"], v, (v >= cut) if mask is None else (v >= cut) & mask)


def score(d, t, z, y, p, split, rows):
    def loss(pred, label, a):
        if label == "categories":
            return sum((pred[q][a] - y[q][a]) ** 2 for q in ("positive", "negative", "mixed", "armed"))
        return (pred[label][a] - y[label][a]) ** 2

    def direction(pred):
        return pred["positive"] - pred["negative"]

    q = p["raw"]["armed"]
    watch = cuts(z, q)
    for scope, a in dict(
        fixed=watch,
        all=np.arange(len(q)),
        reports=cuts(z, q, z["report"]),
        steps=cuts(z, q, z["step"], 0.5),
        new=cuts(z, q, z["new"]),
    ).items():
        if len(a) < 35:
            continue
        stats = bootstrap(d, z["r"][a])
        for label in ("armed", "duel", "positive", "negative", "categories"):
            for key, ref in (
                ("cal", "raw"),
                ("global", "raw"),
                ("cal", "global"),
                ("motion", "raw"),
                ("motion", "economy"),
                ("motion", "wrong"),
                ("motion", "stale"),
                ("raw", "plain"),
                ("economy", "raw"),
                ("factor", "raw"),
                ("factor", "compact"),
                ("reaction", "factor"),
                ("shrunk", "reaction"),
                ("shrunk", "compact"),
                ("shrunk", "raw"),
                ("compact", "prior"),
                ("compact", "neighbor"),
                ("compact", "status"),
                ("compact", "health"),
                ("compact", "raw"),
            ):
                if label == "armed" and key in ("prior", "factor", "compact", "reaction", "shrunk"):
                    continue
                if scope == "all" and key == "cal":
                    continue
                if scope not in ("all", "fixed") and (
                    label != "armed" or split != "strict" or key not in ("cal", "motion")
                ):
                    continue
                score = loss(p[key], label, a)
                b = loss(p[ref], label, a)
                rate = y[label][a].mean() if label != "categories" else np.nan
                prob = p[key][label][a].mean() if label != "categories" else np.nan
                rows.append(
                    dict(
                        scope=scope,
                        split=split,
                        label=label,
                        model=key,
                        reference=ref,
                        n=len(a),
                        loss=score.mean(),
                        rate=rate,
                        pred=prob,
                        prior=b.mean(),
                        **stats(b - score),
                    )
                )
    for key in ("raw", "economy", "motion", "cal"):
        for threshold in (0.5, 0.6, 0.65):
            a = cuts(z, p[key]["armed"], cut=threshold)
            if len(a) < 20:
                continue
            obs = y["armed"][a]
            stats = bootstrap(d, z["r"][a])(obs * 1.0)
            rows.append(
                dict(
                    scope="first",
                    split=split,
                    label="armed",
                    model=key,
                    cut=threshold,
                    n=len(a),
                    hits=obs.sum(),
                    pred=p[key]["armed"][a].mean(),
                    rate=obs.mean(),
                    early=y["early"][a].sum(),
                    good=y["positive"][a].sum(),
                    bad=y["negative"][a].sum(),
                    duel=y["duel"][a].sum(),
                    median=np.median(z["weapon"][a[obs]]) / 64 if obs.any() else np.nan,
                    **stats,
                )
            )
    # First role calls are prospective. Use the joint outcome probability
    # for the actual chosen player, without selecting on future exchanges.
    for key in ("compact", "raw", "motion"):
        for label in ("negative", "positive"):
            for cut in (0.18, 0.25):
                a = cuts(z, p[key][label], cut=cut)
                if len(a) < 20:
                    continue
                v = y[label][a]
                lag = z["duel"][a[v]]
                rows.append(
                    dict(
                        scope="role",
                        split=split,
                        label=label,
                        model=key,
                        cut=cut,
                        n=len(a),
                        hits=v.sum(),
                        pred=p[key][label][a].mean(),
                        rate=v.mean(),
                        early=y["early"][a].sum(),
                        good=y["positive"][a].sum(),
                        bad=y["negative"][a].sum(),
                        duel=y["duel"][a].sum(),
                        wins=z["won"][a].sum(),
                        median=np.median(lag) / 64 if len(lag) else np.nan,
                        **bootstrap(d, z["r"][a])(v * 1.0),
                    )
                )
                if key == "compact" and split == "strict" and label == "negative" and cut == 0.25:
                    for mask in (y["negative"], y["positive"], ~y["armed"] & ~y["early"]):
                        subset = a[mask[a] & z["report"][a]]
                        if not len(subset):
                            continue
                        i = subset[p[key][label][subset].argmax()]
                        j = z["b"][i]
                        row = d.iloc[z["r"][i]]
                        print(
                            "role",
                            row.demo,
                            row["round"],
                            t["seconds"][j],
                            "victim/helper",
                            t["j"][j] + 1,
                            t["order"][j, z["k"][i]] + 1,
                            "hp,armed,plus,minus",
                            t["now"][j, z["k"][i], 5],
                            q[i],
                            p[key]["positive"][i],
                            p[key]["negative"][i],
                            "weapon,out,in,dt",
                            z["weapon"][i],
                            z["outgoing"][i],
                            z["incoming"][i],
                            z["dt"][i],
                            "step/gun",
                            z["step"][i],
                            z["noise"][i],
                            "win",
                            z["won"][i],
                        )
    # Among the raw watchlist, discriminate favorable assistance from
    # potentially costly involvement. Model scores alone assign sides.
    net = y["positive"] * 1.0 - y["negative"]
    for key in ("raw", "economy", "motion", "stale", "wrong", "compact", "factor", "shrunk"):
        delta = direction(p[key])
        for cut in (0, 0.05):
            for role, keep in [("positive", delta > cut), ("negative", delta < -cut)]:
                a = watch[keep[watch]]
                if len(a) < 10:
                    continue
                active = y["armed"][a]
                rows.append(
                    dict(
                        scope="watch",
                        split=split,
                        label=role,
                        model=key,
                        n=len(a),
                        cut=cut,
                        hits=active.sum(),
                        early=y["early"][a].sum(),
                        good=y["positive"][a].sum(),
                        bad=y["negative"][a].sum(),
                        wins=z["won"][a].sum(),
                        rate=net[a].mean(),
                        pred=delta[a].mean(),
                        **bootstrap(d, z["r"][a])(net[a]),
                    )
                )
                if split == "strict" and key == "motion" and role == "negative" and cut == 0:
                    for mask in (y["negative"], y["positive"], ~y["armed"] & ~y["early"]):
                        pick = a[mask[a] & z["report"][a]]
                        if not len(pick):
                            continue
                        i = pick[delta[pick].argmin()]
                        j = z["b"][i]
                        row = d.iloc[z["r"][i]]
                        print(
                            row.demo,
                            row["round"],
                            t["seconds"][j],
                            "victim/helper",
                            t["j"][j] + 1,
                            t["order"][j, z["k"][i]] + 1,
                            "raw,adjusted,plus,minus",
                            q[i],
                            p["cal"]["armed"][i],
                            p[key]["positive"][i],
                            p[key]["negative"][i],
                            "weapon,out,in,dt",
                            z["weapon"][i],
                            z["outgoing"][i],
                            z["incoming"][i],
                            z["dt"][i],
                            "step/gun",
                            z["step"][i],
                            z["noise"][i],
                            "win",
                            z["won"][i],
                        )
    # Future-informative subset is diagnostic only. Compare discrimination
    # with a neutral even split, assigning both credible failure modes.
    for scope, ids in (("resolved", np.arange(len(q))), ("called_resolved", watch)):
        a = ids[(y["positive"] | y["negative"])[ids]]
        v = y["positive"][a]
        stats = bootstrap(d, z["r"][a])

        def conditional(s, a=a):
            u = s["positive"][a]
            h = u + s["negative"][a]
            return np.divide(u, h, out=np.full_like(u, 0.5), where=h > 0)

        for key, ref in (
            ("raw", "coin"),
            ("motion", "coin"),
            ("motion", "raw"),
            ("motion", "wrong"),
            ("motion", "stale"),
            ("compact", "raw"),
            ("factor", "raw"),
            ("shrunk", "raw"),
            ("shrunk", "compact"),
        ):
            b = conditional(p[ref]) if ref != "coin" else 0.5
            prob = conditional(p[key])
            out = (v - prob) ** 2
            rows.append(
                dict(
                    scope=scope,
                    split=split,
                    label="positive",
                    model=key,
                    reference=ref,
                    n=len(v),
                    hits=v.sum(),
                    rate=v.mean(),
                    pred=prob.mean(),
                    loss=out.mean(),
                    **stats((b - v) ** 2 - out),
                )
            )


def main():
    d = development()[0]
    t, z, base, original = sample(d)
    y = goals(t, z, original)
    x, forms = layout(t, z, base, scan(d, t, z))
    x, f = add_motion(t, z, x, forms)
    print(len(z["r"]), x.shape, {k: int(v.sum()) for k, v in y.items()}, flush=True)
    rows = []
    for split, p in estimate(d, z, x, f, y):
        score(d, t, z, y, p, split, rows)
        print(split, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "zunyiteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
