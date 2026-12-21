"""Where does a CT's opening route actually lead? Development only.

At the regular ten-second pause, fix the site nearest the C4 carrier by
radar route distance. For dropped C4 use attacking concentration. Stable
means a living CT is within 650 directed route units for at least 16 of
the next 20 half-second observations AND is there at +10s. Three early
ends have no later presence. This is a sampled location criterion, not
ownership, actual sight or intention. See Birchstart for label creation.

Consider destinations on the local directed navigation graph out to
1720 route units from each observed pose. Weight nav centers by a proxy
for local cell area, favor shorter detours, and average over bands around
325, 625, 925 and 1250 units. Each feature is the weighted share within
650 route units of the fixed site. Angular weights compare the direction
to these possible destinations against recent movement, horizontal yaw
or both. Another set of features uses a shorter 1050-unit neighborhood
and soft access exp(-route/850). Destinations need only be reachable.
A path can bend, and a player can stop or reverse before reaching them.

Graph is a pooled logistic model on current body and opportunity,
exits, momentum, aim and boundary interactions. Move reproduces the
previous motion model. Neutral uses only the local topology and speed
beyond Body. Shuffle rotates the added block among living defenders.
Corridor uses only the longer exit bands beyond Body and speed. Other
and stale replace only yaw for those bands at the same observer pose.
Use each panel's original development training masks. Strict excludes
series, tournament, both teams and map. Score each living CT equally.
Alerts choose just the highest-scoring CT when above a fixed threshold.
Compare observed Stable rates with pre-selection scores after selection.

Additional strict tests forecast moving 150 route units closer or
further over the next 2s while surviving, and dealing opposing HP damage
first within 5s against the nearest T at the pause. Any weapon counts.
Exposed and Support subgroups had possible enemy sight, local gunfire or
an in-radius step proxy on this player or a teammate during 8-9s, using
Birchstart's windows. These are conditional forecasts, not evidence of
perception, response intent or causality.

T-win sensitivity starts from held Birchblend both. Count_prior subtracts
.05 times the sum over CTs of Graph minus Move probabilities. Count2
doubles this coefficient. Cover_prior uses a probability of at least one
under a conditional independence approximation. Relative_face subtracts
.08 times the yaw-weighted minus unweighted soft access at about 675
units, summed over CTs with a different CT within 1100 of any T at one
of the last four half-second endpoints. Scale by one minus current
opening exposure. Joined adds Relative_face to Count_prior. Double adds
Relative_face to Count2. Link_double attenuates the latter by 4p(1-p),
p the old win forecast. All adjustments use original feasible bounds.
No held model score enters another fit. The review and clock variants
are scored with equal weight per opening. Positive gains favor the new
forecast. ECE uses ten equal-width bins. All choices, including weights
and control families, were explored on overlapping development samples.
The series intervals condition on estimates and omit search uncertainty.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from birchstart16 import logit, sample
from gapradar16 import sites
from history16 import OUT
from larchearly16 import LINK
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from shoalgap16 import estimates
from zephyrstart16 import backup


def build(z):
    path = OUT / "cedarstart-local.npz"
    if path.exists():
        with np.load(path) as w:
            np.testing.assert_array_equal(w["r"], z["r"])
            return w["x"]
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    h = z["h"]
    n = len(h)
    out = np.zeros((n, 2, 2, 10, 17), "f")
    for name, ix in z["f"].groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{name}.json")
        ids = list(sites(name, tree.data, meta["de_" + name]))
        dist = np.stack([dijkstra(adj.T, indices=p, min_only=True) for p in ids], axis=1)
        line = np.stack([cKDTree(tree.data[p]).query(tree.data)[0] for p in ids], axis=1)
        dist = np.maximum(np.where(np.isfinite(dist), dist, line), line)
        # Vertex density correction: give a lightly sampled passage more
        # weight than a similarly sized patch with many small nav cells.
        scale = tree.query(tree.data, k=6)[0][:, -1].clip(55, 250)
        values = np.hstack([np.exp(-dist / 850), (dist <= 650) * 1.0])
        rr, j = np.where(z["live"][ix])
        s = ix[rr]
        for time, t in enumerate((-5, -1)):
            xyz = h[s, t, j, :3]
            old = h[s, t - 1, j, :3]
            velocity = xyz - old
            speed = np.linalg.norm(velocity, axis=1)
            yaw = np.deg2rad(h[s, t, j, 3])
            face = np.c_[np.cos(yaw), np.sin(yaw), np.zeros(len(rr))]
            err, node = tree.query(xyz)
            centers, back = np.unique(node, return_inverse=True)
            nav = dijkstra(adj, indices=centers, limit=1050)
            for begin in range(0, len(s), 200):
                block = slice(begin, begin + 200)
                route = nav[back[block]]
                a, b = np.where(np.isfinite(route))
                cost = route[a, b]
                idx = begin + a
                gap = tree.data[b] - xyz[idx]
                norm = np.linalg.norm(gap, axis=1).clip(min=10)
                unit = gap / norm[:, None]
                cos = (unit * velocity[idx]).sum(1) / speed[idx].clip(min=36)
                aim = (unit * face[idx]).sum(1)
                radius = (cost + np.minimum(norm, 120) * 0.55).clip(min=10)
                weights = scale[b] ** 1.5
                e = np.exp(-((radius / 570) ** 2)) * weights
                short = weights * np.exp(-(((radius - 235) / 175) ** 2))
                far = weights * np.exp(-(((radius - 675) / 245) ** 2))
                proj = cos * 3.5 + aim * 0.5

                def avg(q, a=a, b=b, values=values, length=route.shape[0]):
                    # Normalize separately for each player's current start.
                    denom = np.bincount(a, q, minlength=length)
                    raw = np.stack([np.bincount(a, q * x, minlength=length) for x in values[b].T], axis=1)
                    return (raw / denom[:, None]).reshape(length, 2, 2).transpose(0, 2, 1)

                stats = [
                    avg(q)
                    for q in (
                        e,
                        short,
                        far,
                        short * np.exp(proj),
                        far * np.exp(proj),
                        short * np.exp(-proj),
                        far * np.exp(-proj),
                        far * np.exp(aim * 3.5),
                    )
                ]
                results = np.concatenate(
                    stats + [np.broadcast_to((err[block] / 180)[:, None, None], (len(route), 2, 1))], axis=2
                )
                out[s[block], time, :, j[block]] = results
    assert np.isfinite(out).all()
    np.savez(path, r=z["r"], x=out)
    return out


def horizons(z, path=OUT / "cedarstart-corridors-local.npz"):
    if path.exists():
        with np.load(path) as w:
            np.testing.assert_array_equal(w["r"], z["r"])
            return w["x"]
    folder = Path.home() / ".awpy"
    meta = json.loads((folder / "maps/map-data.json").read_text())
    h = z["h"]
    out = np.zeros((len(h), 10, 4, 6, 2), dtype="f")
    for name, ix in z["f"].groupby("map").indices.items():
        tree, adj = graph(folder / "navs" / f"de_{name}.json")
        areas = list(sites(name, tree.data, meta["de_" + name]))
        cost = np.stack([dijkstra(adj.T, indices=p, min_only=True) for p in areas], axis=1)
        line = np.stack([cKDTree(tree.data[p]).query(tree.data)[0] for p in areas], axis=1)
        inside = np.maximum(np.where(np.isfinite(cost), cost, line), line) <= 650
        scale = tree.query(tree.data, k=6)[0][:, -1].clip(55, 250)
        rr, j = np.where(z["ct"][ix])
        s = ix[rr]
        xyz = h[s, -1, j, :3]
        move = xyz - h[s, -2, j, :3]
        speed = np.linalg.norm(move, axis=1)
        yaw = np.deg2rad(h[s, -1, j, 3])
        aim = np.c_[np.cos(yaw), np.sin(yaw), np.zeros(len(rr))]
        _, node = tree.query(xyz)
        centers, back = np.unique(node, return_inverse=True)
        paths = dijkstra(adj, indices=centers, limit=1720)
        for begin in range(0, len(s), 128):
            block = slice(begin, begin + 128)
            route = paths[back[block]]
            a, b = np.where(np.isfinite(route))
            idx = begin + a
            # A passage can bend away, compare the actor's current
            # travel axis to reachable end points with a detour discount.
            v = tree.data[b] - xyz[idx]
            norm = np.linalg.norm(v, axis=1).clip(min=10)
            unit = v / norm[:, None]
            vel = (unit * move[idx]).sum(1) / speed[idx].clip(min=50)
            forward = (unit * aim[idx]).sum(1)
            density = scale[b] ** 1.5
            lengths = route[a, b] + 0.35 * np.minimum(norm, 140)
            presence = inside[b, z["focus"][s[idx]]]
            for t, dist in enumerate([325, 625, 925, 1250]):
                e = density * np.exp(-(((lengths - dist) / 240) ** 2)) * np.minimum(norm / (lengths + 0.001), 1)
                # Unweighted motion, velocity, orientation, aligned,
                # reverse and extrapolation toward the current weapon aim.
                for k, angle in enumerate(
                    [0, 5 * vel, 5 * forward, 3 * vel + 3 * forward, -3 * vel - 3 * forward, 7 * forward + 2 * vel]
                ):
                    w = e * np.exp(angle)
                    p = np.bincount(a, w * presence) / np.bincount(a, w)
                    out[s[block], j[block], t, k, 0] = p
                    out[s[block], j[block], t, k, 1] = p * np.minimum(speed[block] / 125, 1)
    assert np.isfinite(out).all()
    np.savez(path, r=z["r"], x=out)
    return out


def inputs(z):
    x = build(z)
    with np.load(OUT / "oakgrid-local.npz") as q:
        focus = q["focus"][np.searchsorted(q["r"], z["r"])]
    row = np.arange(len(x))
    here = x[row, :, focus]
    away = x[row, :, 1 - focus]
    z.update(here=here, away=away, focus=focus)
    base = z["models"]["move"]
    peer = z["peer"]

    def cov(a):
        return np.dstack([a, a * z["at"][:, :, None]])

    def block(t, mode):
        a = here[:, t]
        geometry = a[:, :, [0, 1, 3, 5, 16]]
        step = a[:, :, mode : mode + 4]
        turn = step - a[:, :, 2:6]
        return np.dstack([geometry, turn, a[:, :, 15], turn[:, :, 3] * z["speed"] / 225])

    true = block(1, 6)
    lag = block(0, 6)
    opposite = block(1, 10)
    direction = here[:, 1, :, 6:10] - here[:, 1, :, 2:6]
    static = here[:, 1, :, :6]
    labels = horizons(z)
    z["horizon"] = labels
    close = labels[:, :, :, 3, 0]
    look = labels[:, :, :, 2, 0]
    still = labels[:, :, :, 0, 0]
    velocity = labels[:, :, :, 1, 0]
    line = labels[:, :, :, 5, 0]
    rev = labels[:, :, :, 4, 0]
    h = z["h"]
    current = np.linalg.norm(h[:, -1, :, :3] - h[:, -2, :, :3], axis=2)
    moving = current.clip(max=125) / 125
    compact = z["models"]["body"]
    fast = np.dstack([moving, moving * z["center"], z["speed"] / 250, moving * z["at"]])
    chase = np.dstack([close, look, velocity, line])
    neutral = np.dstack([compact, static, cov(still), fast])
    flipped = np.dstack([compact, opposite, cov(rev), fast])
    block_graph = np.dstack([true, cov(chase), fast])
    shuffle = np.dstack([compact, block_graph[row[:, None], peer]])

    def replace_yaw(label):
        op = z[label]
        candidate = np.dstack([op[:, :, :, j, 0] for j in [3, 2, 1, 5]])
        return np.dstack([compact, cov(candidate), fast])

    return dict(
        other=replace_yaw("other"),
        stale=replace_yaw("stale"),
        move=base,
        neutral=neutral,
        flipped=flipped,
        shuffle=shuffle,
        equal=np.dstack([compact, cov(still)]),
        speed=np.dstack([compact, fast]),
        direction=np.dstack([compact, cov(close)]),
        velocity=np.dstack([compact, cov(velocity)]),
        look=np.dstack([compact, cov(look)]),
        reverse_aim=np.dstack([compact, cov(rev)]),
        shaft=np.dstack([compact, cov(line)]),
        corridor=np.dstack([compact, cov(chase), fast]),
        graph=np.dstack([compact, true, cov(chase), fast]),
        local=np.dstack([base, cov(static)]),
        path=np.dstack([base, cov(true)]),
        reverse=np.dstack([base, cov(opposite)]),
        peer=np.dstack([base, cov(true[row[:, None], peer])]),
        lag=np.dstack([base, cov(lag)]),
        toward=np.dstack([base, cov(direction)]),
        bare=np.dstack([z["models"]["body"], cov(true)]),
        zone=np.dstack([z["models"]["path"], cov(true)]),
    )


def fit(z, models, keys, s):
    i, j = np.where(z["ct"])
    y = z["by_actor"]["stable"][i, j].astype(float)
    tr, te = z["folds"][s]
    p = {}
    for key in keys:
        a = models[key][i, j]
        out = np.zeros_like(z["live"], dtype=float)
        for train, test in zip(tr, te, strict=True):
            b = test[i]
            if b.any():
                out[i[b], j[b]] = logit(a, y, train[i], b).clip(0.001, 0.999)
        p[key] = out
    return p


def stats(frame, models, ref, names, y, scope, s, rows, policy="actor"):
    base = models[ref]
    scores = np.stack([models[k] for k in names], 1)
    err = (scores - y[:, None]) ** 2
    baseline = (base - y) ** 2
    diff = baseline[:, None] - err
    ci, n, up = estimates(frame, diff)

    def ece(p):
        return abs(np.bincount((10 * p).astype(int).clip(0, 9), p - y)).sum() / len(p)

    def ll(p):
        return -np.log(np.where(y, p, 1 - p).clip(1e-7)).mean()

    for j, k in enumerate(names):
        p = models[k]
        rows.append(
            dict(
                mode=policy,
                scope=scope,
                split=s,
                ref=ref,
                model=k,
                n=len(p),
                events=y.sum(),
                predicted=p.mean(),
                observed=y.mean(),
                base=baseline.mean(),
                score=err[:, j].mean(),
                gain=diff[:, j].mean(),
                low=ci[0, j],
                high=ci[1, j],
                series=n,
                up=up[j],
                ece_ref=ece(base),
                ece=ece(p),
                log_gain=ll(base) - ll(p),
                bias=p.mean() - y.mean(),
            )
        )


def train(z, models, s, rows):
    train, test = z["folds"][s]
    active = test.any(0)
    keys = ["move", "graph", "bare", "neutral", "shuffle"]
    if s == "strict":
        keys += [
            "other",
            "stale",
            "flipped",
            "direction",
            "look",
            "velocity",
            "equal",
            "path",
            "corridor",
            "shaft",
            "reverse_aim",
            "zone",
        ]
    raw = fit(z, models, keys, s)
    p = {k: q[active] for k, q in raw.items()}
    f = z["f"][active].reset_index(drop=True)
    mask = z["ct"][active]
    i, j = np.where(mask)
    actor = {k: v[i, j] for k, v in p.items()}
    y = z["by_actor"]["stable"][active]
    np.savez(OUT / f"cedarstart-{s}-local.npz", r=z["r"][active], stable=y, **p)
    if s == "strict":
        with np.load(OUT / "birchstart-player-local.npz") as w:
            np.testing.assert_allclose(p["move"], w["move"], atol=1e-7)
    stats(f.iloc[i], actor, "move", keys[1:], y[i, j], "all", s, rows)
    for name in ["bare", "neutral", "shuffle"] + (["flipped", "velocity", "corridor"] if s == "strict" else []):
        stats(f.iloc[i], actor, name, ["graph"], y[i, j], "all", s, rows)
    if s == "strict":
        for name in ("stale", "other"):
            stats(f.iloc[i], actor, name, ["corridor"], y[i, j], "all", s, rows)
        for m in sorted(f["map"].unique()):
            ok = f["map"].to_numpy()[i] != m
            stats(
                f.iloc[i[ok]],
                {k: t[ok] for k, t in actor.items()},
                "move",
                ["graph"],
                y[i[ok], j[ok]],
                "omit_" + m,
                s,
                rows,
            )
    for key in ["graph", "move", "bare", "neutral"]:
        top = p[key].max(1)
        who = p[key].argmax(1)
        hit = y[np.arange(len(y)), who]
        for threshold in (0.5, 0.7, 0.8, 0.9):
            flag = top >= threshold
            if not flag.any():
                continue
            ci, n, _ = estimates(f[flag], hit[flag, None].astype(float))
            rows.append(
                dict(
                    mode="alert",
                    scope=str(threshold),
                    split=s,
                    ref="highest",
                    model=key,
                    n=flag.sum(),
                    events=hit[flag].sum(),
                    predicted=top[flag].mean(),
                    observed=hit[flag].mean(),
                    low=ci[0, 0],
                    high=ci[1, 0],
                    series=n,
                )
            )
        if s == "strict":
            for m, g in f.groupby("map").indices.items():
                a = g[top[g] >= 0.8]
                if len(a):
                    rows.append(
                        dict(
                            mode="alert_map",
                            scope=m,
                            split=s,
                            ref="highest",
                            model=key,
                            n=len(a),
                            events=hit[a].sum(),
                            predicted=top[a].mean(),
                            observed=hit[a].mean(),
                        )
                    )
    print(s, len(f), flush=True)
    return p


def turns(z):
    # Same pose, angle-only destination mass using the 625-unit cone.
    # Replace only the facing player's yaw in two controls.
    lag = z["h"].copy()
    lag[:, -1, :, 3] = lag[:, -5, :, 3]
    other = z["h"].copy()
    other[:, -1, :, 3] = other[np.arange(len(other))[:, None], -1, z["peer"], 3]
    for key, x in dict(stale=lag, other=other).items():
        z[key] = horizons({**z, "h": x}, OUT / f"cedarstart-{key}-local.npz")


def adjustments(z, p, use):
    # Scores below are sensitivity probes on held forecasts, not extra fits.
    def cover(t):
        return 1 - np.prod(1 - t, axis=1)

    cur = p["graph"]
    prev = p["move"]
    ctl = p["neutral"]
    live = z["live"][use]
    gate = z["gate"][use]
    ct = z["ct"][use]
    row = np.arange(len(cur))
    peer = z["peer"][use]
    risk = z["unit"][use] / 0.16
    credit = z["delta"][use]
    current = z["center"][use]
    away = z["alt"][use]
    old = z["home"][use, 0]
    old_away = z["remote"][use, 0]
    here = z["here"][use]
    remote = z["away"][use]
    safe = risk * gate
    front = here[:, 1]
    rear = remote[:, 1]
    out = {}
    for key, v in dict(prior=prev, neutral=ctl, shuffle=p["shuffle"], bare=p["bare"]).items():
        out["cover_" + key] = 0.05 * (cover(cur) - cover(v))
        out["count_" + key] = 0.05 * (cur - v).sum(1)
        out["local_" + key] = 0.05 * ((cur - v) * gate).sum(1)
        out["mover_" + key] = 0.5 * ((cur - v) * credit).sum(1)
    out["ready"] = (credit * (cur - 0.5)).sum(1)
    out["wrong_ready"] = (credit * (cur[row[:, None], peer] - 0.5)).sum(1)
    out["joint"] = 0.05 * ((cur - prev) * backup(away)).sum(1)
    out["open"] = 0.05 * ((cur - prev) * (1 - backup(current))).sum(1)
    out["waver"] = 0.05 * ((cur - prev) * (1 - safe) * ct).sum(1)
    out["attack"] = 0.05 * ((cur - prev) * (z["immediate"][use])).sum(1)
    out["retreat"] = 0.05 * (cur * (1 - cur) * z["advance"][use]).sum(1)
    out["spare"] = 0.05 * (cover(cur) - cover(prev)) * (1 - 2 * gate.any(1))
    # Nearby passage mass: current and at -2s, independent of outcomes.
    first = current * backup(away)
    second = old * backup(old_away)
    for name, j in dict(short=6, long=8, reverse=12, equal=4, face=14).items():
        own = front[:, :, j] - current
        comp = backup(rear[:, :, j]) - backup(away)
        direct = front[:, :, j] * backup(rear[:, :, j])
        prior = here[:, 0, :, j] * backup(remote[:, 0, :, j])
        out["near_" + name] = 0.08 * (own * safe).sum(1)
        out["alt_" + name] = 0.08 * (comp * safe * current).sum(1)
        out["both_" + name] = 0.08 * ((direct - first) * safe).sum(1)
        out["pair_" + name] = 0.08 * ((direct - prior) * safe).sum(1)
        out["slide_" + name] = 0.08 * ((direct - prior - first + second) * safe).sum(1)
        out["delta_" + name] = 0.08 * ((front[:, :, j] - here[:, 0, :, j]) * safe).sum(1)
        out["escape_" + name] = 0.05 * ((front[:, :, j + 1] - here[:, 0, :, j + 1]) * safe).sum(1)
        out["relative_" + name] = 0.08 * ((front[:, :, j] - front[:, :, 4]) * safe).sum(1)
        out["leave_" + name] = 0.05 * ((front[:, :, j + 1] - front[:, :, 5]) * safe).sum(1)
        out["unguarded_" + name] = 0.05 * ((front[:, :, j + 1] - front[:, :, 5]) * (1 - backup(current)) * ct).sum(1)
        out["rival_" + name] = -0.05 * ((front[:, :, j] - front[:, :, 4]) * (live & ~ct)).sum(1)
    # The half-sum and sum have no fitted weights. Angles and pooled
    # coverage are both available before the forecast is scored.
    frontier = out["relative_face"]
    actor = out["count_prior"]
    out["joined"] = actor + frontier
    out["average"] = 0.5 * out["joined"]
    out["joined_area"] = actor + out["leave_face"]
    out["pooled"] = out["cover_prior"] + frontier
    out["counts"] = out["count_neutral"] + frontier
    out["identity"] = out["count_shuffle"] + frontier
    out["smaller"] = 0.5 * actor + frontier
    out["double"] = 2 * actor + frontier
    out["louder"] = actor + 2 * frontier
    out["face_no_gate"] = 0.08 * ((front[:, :, 14] - front[:, :, 4]) * risk).sum(1)
    out["face_wrong_gate"] = 0.08 * ((front[:, :, 14] - front[:, :, 4]) * risk * gate[row[:, None], peer]).sum(1)
    out["face_reverse"] = -frontier
    out["combined"] = actor + out["relative_long"]
    out["joined_old"] = actor + 0.08 * ((here[:, 0, :, 14] - here[:, 0, :, 4]) * safe).sum(1)
    out["face_old"] = out["joined_old"] - actor
    out["face_alt"] = 0.08 * ((rear[:, :, 14] - rear[:, :, 4]) * safe).sum(1)
    out["joined_alt"] = actor + out["face_alt"]
    out["face_assign"] = 0.08 * ((front[:, :, 14] - front[:, :, 4])[row[:, None], peer] * safe).sum(1)
    out["joined_free"] = actor + out["face_no_gate"]
    out["joined_mistake"] = actor + out["face_assign"]
    out["minus"] = actor - frontier
    for variant in ("horizon", "other", "stale"):
        a = z[variant][use]
        for horizon in [0, 1, 2, 3]:
            shift = 0.05 * ((a[:, :, horizon, 2, 0] - a[:, :, horizon, 0, 0]) * safe).sum(1)
            out[f"{variant}_{horizon}"] = shift
            out[f"price_{variant}_{horizon}"] = actor + shift
    out["count2"] = 2 * actor
    out["count3"] = 3 * actor
    out["count4"] = 4 * actor
    out["count_half"] = 0.5 * actor
    out["count_clip"] = np.clip(2 * actor, -0.025, 0.025)
    out["double_clip"] = np.clip(2 * actor + frontier, -0.035, 0.035)
    out["combined_clip"] = np.clip(actor + frontier, -0.025, 0.025)
    out["half_angle"] = 2 * actor + 0.5 * frontier
    out["doubled_neutral"] = 2 * out["count_neutral"] + frontier
    out["doubled_control"] = 2 * out["count_shuffle"] + frontier
    out["doubled_cover"] = 2 * out["cover_prior"] + frontier
    out["doubled_stale"] = 2 * actor + out["face_old"]
    out["doubled_short"] = 2 * actor + out["horizon_0"]
    out["doubled_other"] = 2 * actor + out["other_0"]
    out["doubled_mistake"] = 2 * actor + out["face_assign"]
    out["doubled_area"] = 2 * actor + out["leave_face"]
    out["doubled_free"] = 2 * actor + out["face_no_gate"]
    out["graph_own"] = 0.05 * cur.sum(1)
    out["move_own"] = 0.05 * prev.sum(1)
    out["graph_minus"] = 0.05 * (cur - ct * z["at"][use]).sum(1)
    return out


def winners(z, p, s, rows):
    use = z["folds"][s][1].any(0)
    frame = z["f"][use].reset_index(drop=True)
    y = frame.win.to_numpy()
    adjust = adjustments(z, p, use)
    np.savez(OUT / f"cedarstart-adjust-{s}-local.npz", r=z["r"][use], **{k: -v for k, v in adjust.items()})
    for policy in ["clock", "review"]:
        with np.load(OUT / f"birchblend-{s}-{policy}-local.npz") as a:
            k = np.searchsorted(a["r"], z["r"][use])
            np.testing.assert_array_equal(a["r"][k], z["r"][use])
            old = a["both"][k]
        with np.load(OUT / f"yarnflow-{s}-{policy}-local.npz") as a:
            np.testing.assert_array_equal(a["r"][k], z["r"][use])
            flow = a["relay_none"][k] @ LINK
        probs = {key: (old - v).clip(flow[:, 3], 1 - flow[:, 2]) for key, v in adjust.items()}
        for key in ("count_prior", "count2", "joined", "double"):
            probs["link_" + key] = (old - 4 * old * (1 - old) * adjust[key]).clip(flow[:, 3], 1 - flow[:, 2])
        probs["birch"] = old
        stats(frame, probs, "birch", list(probs)[:-1], y, "all", s, rows, policy)
        if s == "strict" and policy == "clock":
            for ref in [
                "count2",
                "relative_face",
                "doubled_control",
                "doubled_stale",
                "doubled_mistake",
                "doubled_free",
            ]:
                stats(frame, probs, ref, ["double"], y, "all", s, rows, policy)
            for m in sorted(frame["map"].unique()):
                ok = frame["map"].to_numpy() != m
                stats(
                    frame[ok],
                    {k: v[ok] for k, v in probs.items()},
                    "birch",
                    ["count_prior", "count2", "double", "link_double", "joined", "half_angle"],
                    y[ok],
                    "omit_" + m,
                    s,
                    rows,
                    policy,
                )


def response(z, models, rows):
    # Secondary tasks. No selection based on later combat or survival.
    # A qualifying step, shot or potential sight in the 8-9s window
    # establishes an exposure proxy only. The clock remains exactly 10s.
    r = z["r"]
    with np.load(OUT / "arborstart-routes-local.npz") as w:
        jj = np.searchsorted(w["r"], r)
        np.testing.assert_array_equal(w["r"][jj], r)
        dist = w["dist"][jj]
    with np.load(OUT / "outcomes-local.npz") as w:
        death = w["when"][r]
        hit = w["damage"][r]
    i, j = np.where(z["ct"])
    source = z["nearest"][i, j]
    # Any opposing HP loss, any weapon. Compare times on that frozen
    # opponent pair only, with simultaneous ticks in the negative class.
    deal = hit[i, j, source]
    take = hit[i, source, j]
    first = (deal > 0) & ((deal < take) | (take == 0))
    route = dist[i, :, z["focus"][i], j]
    safe = (death[i, j] == 0) | (death[i, j] > 128)
    change = route[:, 0] - route[:, 4]
    tasks = dict(close2=(change >= 150) & safe, leave2=(change <= -150) & safe, first5=first)
    train, test = z["folds"]["strict"]
    for key, target in tasks.items():
        p = {}
        for name in ["move", "graph", "shuffle"]:
            x = models[name][i, j]
            pred = np.full(len(x), np.nan)
            for tr, te in zip(train, test, strict=True):
                if te.any():
                    pred[te[i]] = logit(x, target.astype(float), tr[i], te[i])
            assert np.isfinite(pred).all()
            p[name] = pred.clip(0.001, 0.999)
        for group, b in dict(
            all=i >= 0, exposed=z["noise"][i, j], support=backup(z["noise"])[i, j].astype(bool)
        ).items():
            scores = {k: v[b] for k, v in p.items()}
            for ref in ("move", "shuffle"):
                stats(z["f"].iloc[i[b]], scores, ref, ["graph"], target[b], group, "strict", rows, key)


def main():
    z = sample()
    turns(z)
    models = inputs(z)
    rows = []
    response(z, models, rows)
    for s in z["folds"]:
        p = train(z, models, s, rows)
        winners(z, p, s, rows)
    pd.DataFrame(rows).to_csv(OUT / "cedarstart.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
