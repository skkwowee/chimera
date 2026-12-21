"""Which T threatens a withdrawing CT? Postplant development replays only.

A withdrawal is a live defender more than 200 units farther from the
plant marker than at plant. This is a geometric screen, not evidence of
intent to save. Score the first observed qualifying clock per survivor
and all such clocks. All models fit on qualifying training clocks only.
Labels refer to attacks strictly after the current tick through round end.
Equipment after the round, survival and future movement never enter a fit.
"""

import numpy as np
import pandas as pd
from fuserisk16 import sets
from gapdouble16 import setup
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from scipy.optimize import minimize


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v / norm(v).clip(min=1e-6)[..., None]


def dot(u, v):
    return (u * v).sum(-1)


def load():
    with np.load(OUT / "fusepulse-local.npz") as z:
        b = dict(z)
    r, x, live, tick = b["r"], b["x"], b["live"], b["tick"]
    with np.load(OUT / "fusefield-local.npz") as start:
        m = np.searchsorted(start["r"], r)
        np.testing.assert_array_equal(start["r"][m], r)
        np.testing.assert_array_equal(start["tick"][m] + b["age"] * 64, tick)
        initial = start["line"][m, -1]
        clean = (x[:, -1, :, 5] == start["x"][m, -1, :, 5]).all(1)
    delta = b["line"][:, -1] - initial
    away = delta > 200
    h, j = np.where(live[:, 5:] & away[:, 5:])
    j += 5
    order = np.lexsort((tick[h], j, r[h]))
    first = np.zeros(len(h), bool)
    first[order[np.unique(r[h[order]] * 10 + j[order], return_index=True)[1]]] = True
    speed = b["line"][h, -1, j] - b["line"][h, 1, j]
    ct = live[h, 5:]
    collective = (~ct | away[h, 5:]).all(1)
    assert live[h, :5].any(1).all()
    return b, dict(
        h=h,
        r=r[h],
        tick=tick[h],
        age=b["age"][h],
        j=j,
        clean=clean[h],
        first=first,
        collective=collective,
        run=speed > 80,
        delta=delta[h, j],
        multiple=ct.sum(1) > 1,
    )


def outcomes(b, z):
    """First firearm attacker and firearm killer for this CT at two horizons.

    Several packets at the first tick from the same attacker count once.
    Multiple distinct first attackers share a tie class with no unique hit.
    """
    with np.load(OUT / "fusecover-events-local.npz") as f:
        assert len(f["done"]) == 83
        events = f["events"]
    r, t, a, v, gun, death = events.T
    g = (a >= 0) & (a < 5) & (v >= 5) & (gun == 1)
    rows = {}
    for key, lag, i, j, _, dead in events[g]:
        rows.setdefault((key, j, dead), []).append((lag, i))
    slot = np.full((len(z["r"]), 2), -1, int)
    wait = np.full_like(slot, 9999)
    for m, (key, j, age) in enumerate(zip(z["r"], z["j"], z["age"], strict=True)):
        for dead in (0, 1):
            possible = rows.get((key, j, dead), [])
            later = [(t - age * 64, i) for t, i in possible if t > age * 64]
            if not later:
                continue
            delay = min(later)[0]
            choices = {i for lag, i in later if lag == delay}
            wait[m, dead] = delay
            slot[m, dead] = next(iter(choices)) if len(choices) == 1 else -2
            assert all(b["live"][z["h"][m], i] for i in choices)
    with np.load(OUT / "fusepulse-labels-local.npz") as f:
        check = f["future"][z["h"], z["j"]]
        assert check[wait[:, 0] <= 192, 1].all() and check[wait[:, 1] <= 192, 0].all()
    return np.c_[slot, np.where(wait <= 192, slot, -1)], wait


def design(b, z):
    """Features for each live T and the selected CT, always at cutoff."""
    h = z["h"]
    g, i = np.where(b["live"][h, :5])
    a, j = h[g], z["j"][g]
    x = b["x"]
    now = x[:, -1]
    live = b["live"]
    age = b["age"][a]
    line = b["line"]
    site = b["bomb"][:, None, :2]
    point = now[..., :2]
    vector = point - site
    direction = unit(vector)
    span = point[a, j] - point[a, i]
    bearing = unit(span)
    gap = norm(now[a, i, :3] - now[a, j, :3])
    near = np.exp(-gap / 700)
    arm = direction[a, i]
    target = direction[a, j]
    lane = dot(arm, target)
    toward = dot(arm, bearing)
    clear = b["wall"] & ~b["smoke"]
    own = np.exp(-b["angle"][a, i, j] / 15)
    back = np.exp(-b["angle"][a, j, i] / 15)
    cues = b["cues"]

    def status(u):
        return np.c_[
            now[a, u, 5] / 100,
            now[a, u, 7] / 5000,
            now[a, u, 14] > 0,
            (now[a, u, 8] > 0) & (now[a, u, 9] == 0),
            np.log1p(cues[a, -2:, u, 0].sum(1)),
            np.log1p(cues[a, -2:, u, 1].sum(1)),
        ]

    count = live.reshape(len(live), 2, 5).sum(2)
    dist = np.c_[age, age >= 20, count[a], gap, near, line[a, -1, i], line[a, -1, j], lane, z["delta"][g]]
    risk = np.c_[
        dist,
        status(i),
        status(j),
        own,
        back,
        clear[a, i, j],
        clear[a, i, j] * own,
        clear[a, j, i] * back,
        now[a, j, 15],
        z["collective"][g],
        z["clean"][g],
    ]
    velocity = point - x[:, 1, :, :2]
    prior = x[:, 1, :, :2] - x[:, 0, :, :2]

    def clamp(v):
        return v * np.minimum(1, 260 / norm(v).clip(1))[..., None]

    velocity, prior = clamp(velocity), clamp(prior)
    vt, vc = velocity[a, i], velocity[a, j]
    radial_t, radial_c = dot(vt, arm), dot(vc, target)
    along = dot(vc, bearing)
    # Account for common egress along the same radial lane, exact CT
    # movement relative to the T, and both players' outward progress.
    baseline = radial_t * toward
    out_t = line[a, -1, i] - line[a, 1, i]
    out_c = line[a, -1, j] - line[a, 1, j]
    escape = np.c_[
        risk,
        norm(vt),
        norm(vc),
        radial_t,
        radial_c,
        out_t,
        out_c,
        dot(unit(vt), unit(vc)),
        lane * np.maximum(radial_t, 0) * np.maximum(radial_c, 0),
        along,
        baseline,
        (baseline - along) * near,
    ]
    peer = rotate(live)
    # Keep each true player's outward motion and the entire escape
    # baseline. Exchange only the lateral component measured relative
    # to that player's own outward direction.
    lateral = velocity - dot(velocity, direction)[..., None] * direction
    tangent = np.stack([-direction[..., 1], direction[..., 0]], axis=2)
    side = dot(lateral, tangent)
    wrong = side[a, peer[a, i], None] * tangent[a, i]
    alt = point[a, peer[a, j]] - point[a, i]
    old = prior[a, i] - dot(prior[a, i], arm)[:, None] * arm

    def chase(extra, axis):
        close = dot(extra, axis)
        return np.c_[
            escape, close, near * close, np.maximum(close, 0) * (1 + own), close * np.maximum(radial_c, 0) / 200
        ]

    forms = dict(
        distance=dist,
        risk=risk,
        escape=escape,
        chase=chase(lateral[a, i], bearing),
        other_t=chase(wrong, bearing),
        other_ct=chase(lateral[a, i], unit(alt)),
        prior=chase(old, bearing),
    )
    # Independent descriptive thresholds in units over the last second.
    # Gap shrinkage alone also counts defenders moving toward the T.
    oldgap = norm(x[a, 1, i, :3] - x[a, 1, j, :3])
    fixed = norm(x[a, 1, i, :3] - now[a, j, :3]) - gap
    closure = oldgap - gap
    flags = dict(
        toward=fixed > 60,
        closing=closure > 40,
        off=dot(lateral[a, i], bearing) > 60,
        shared=(out_t > 80) & (out_c > 80) & (lane > 0.7),
        visible=clear[a, i, j],
        gap=gap,
        near=near,
        live_t=count[a, 0],
        aligned=own,
    )
    return g, i, forms, flags


def navigation(d, b, z, g, i):
    """Directed approach and hypothetical shared exits.

    Per CT, consider nav centers 400–1,200 route units away that increase
    the radial distance from the marker by at least 300 units. These are
    geometric alternatives, not a safe zone or an observed destination.
    Estimate opportunities for a T to reach those centers concurrently,
    and how much the T's preceding motion changed that accessibility.
    """
    from pathlib import Path

    from pairpaths16 import graph
    from scipy.sparse.csgraph import dijkstra

    file = OUT / "fusehunt-routes-local.npz"
    if file.exists():
        with np.load(file) as cache:
            assert cache["features"].shape[1] == 20
            for k in ("r", "tick", "j"):
                np.testing.assert_array_equal(cache[k], z[k])
            np.testing.assert_array_equal(cache["i"], i)
            return cache["features"]
    h = z["h"]
    ct = z["j"]
    xyz = b["x"][:, [0, 1, 4], :, :3]
    features = np.zeros((len(i), 20))
    offsets = np.r_[0, np.cumsum(np.bincount(g))]
    for name, ix in d.iloc[z["r"]].groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        err, nodes = tree.query(xyz[h[ix]])
        unique, inv = np.unique(nodes, return_inverse=True)
        inv = inv.reshape(nodes.shape)
        # Only run searches from used nodes. Unavailable connections
        # revert to line separation for the route distance control.
        paths = dijkstra(adj, indices=unique).astype(np.float32)
        for a, k in enumerate(ix):
            ids = np.arange(offsets[k], offsets[k + 1])
            u = i[ids]
            v = ct[k]
            p = xyz[h[k]]
            direct = norm(p[:, u] - p[-1, v])
            raw = paths[inv[a][:, u], nodes[a, -1, v]]
            support = (err[a][:, u] < 180) & (err[a, -1, v] < 180) & np.isfinite(raw)
            travel = np.where(support, np.maximum(raw, direct), direct)
            recent = (travel[1] - travel[-1]).clip(-260, 260)
            past = (travel[0] - travel[1]).clip(-260, 260)
            features[ids, :6] = np.c_[
                support[-1],
                travel[-1].clip(0, 6000),
                np.exp(-travel[-1] / 1000),
                np.maximum(0, travel[-1] - direct[-1]).clip(0, 2500),
                recent,
                past,
            ]
            if err[a, -1, v] >= 180:
                continue
            outward = norm(tree.data - b["bomb"][h[k]]) - b["line"][h[k], -1, v]
            ctgap = paths[inv[a, -1, v]]
            # Same distance band toward the marker, holding routes,
            # present positions and movement controls fixed.
            inbound = (ctgap >= 400) & (ctgap <= 1200) & (outward <= -300)
            if inbound.any():
                cost = paths[inv[a, -1, u]][:, inbound] - ctgap[inbound]
                valid = err[a, -1, u] < 180
                value = np.exp(-np.maximum(0, cost) / 550) * valid[:, None]
                features[ids, 16:20] = np.c_[valid, value.max(1), value.mean(1), (np.abs(cost) < 250).mean(1) * valid]
            zone = (ctgap >= 400) & (ctgap <= 1200) & (outward >= 300)
            if not zone.any():
                continue
            # Give each center equal weight, then vary the same weights
            # by the CT's last second of motion, including its reversal.
            dv = p[-1, v, :2] - p[1, v, :2]
            alignment = unit(tree.data[zone, :2] - p[-1, v, :2]) @ dv
            now = paths[inv[a, -1, u]][:, zone]
            before = paths[inv[a, 1, u]][:, zone]
            valid = err[a, -1, u] < 180
            lead = now - ctgap[zone]
            near = np.exp(-np.maximum(0, lead) / 550) * valid[:, None]
            previous = np.exp(-np.maximum(0, before - ctgap[zone]) / 550) * (err[a, 1, u, None] < 180)
            change = near - previous
            change[~valid | (err[a, 1, u] >= 180)] = 0
            features[ids, 6:10] = np.c_[valid, near.max(1), near.mean(1), (np.abs(lead) < 250).mean(1) * valid]
            features[ids, 10] = change.mean(1)
            features[ids, 11] = change.max(1)
            for col, sign in [(12, 1), (14, -1)]:
                w = np.exp(sign * alignment.clip(-250, 250) / 90)
                w /= w.sum()
                features[ids, col] = near @ w
                features[ids, col + 1] = change @ w
        del paths
    assert np.isfinite(features).all()
    np.savez_compressed(file, r=z["r"], tick=z["tick"], j=z["j"], i=i, features=features)
    return features


def paths(d, b, z, g, i, forms, flags):
    nav = navigation(d, b, z, g, i)
    h = z["h"][g]
    j = z["j"][g]
    route = b["route"]
    inward = route[h, -1, j] - route[h, 1, j]
    escape = forms["escape"]
    location = np.c_[nav[:, :4], route[h, -1, i], route[h, -1, j], inward, route[h, -1, i] - route[h, 1, i]]
    # Current route features, then additional movement channels.
    spatial = np.c_[escape, location]
    access = np.c_[spatial, nav[:, 6:10]]
    closer = nav[:, 4]
    change = np.c_[closer, closer * nav[:, 2], closer * np.maximum(inward, 0).clip(0, 260), nav[:, 10:12]]
    # Keep spatial associations fixed, shift only directed movement.
    alt = rotate(b["live"])[h, i]
    order = np.searchsorted(g * 10 + i, g * 10 + alt)
    np.testing.assert_array_equal(i[order], alt)
    np.testing.assert_array_equal(g[order], g)
    forms.update(
        route=spatial,
        access=access,
        inbound=np.c_[spatial, nav[:, 16:20]],
        intercept=np.c_[access, change],
        swapped=np.c_[access, change[order]],
        lead=np.c_[access, nav[:, 12:14]],
        reverse=np.c_[access, nav[:, 14:16]],
    )
    flags.update(
        route=nav[:, 1],
        support=nav[:, 0] > 0,
        advance=closer > 80,
        outward=inward > 80,
        exit=nav[:, 7] > 0.65,
        available=nav[:, 6] > 0,
    )
    return forms, flags


def fit(x, y, group, a, b):
    """Conditional choice across living Ts and a shared null alternative.

    Four independent ridge logits share an optimizer. The null logit is
    fixed to zero. The other intercepts are unpenalized. Never filter a
    training or held CT by what happens after the selection clock.
    """
    train, test = a[group], b[group]
    mu, sd = x[train].mean(0), x[train].std(0).clip(0.05)

    def scale(rows):
        return np.ascontiguousarray(np.c_[np.ones(rows.sum()), ((x[rows] - mu) / sd).clip(-5, 5)], float)

    design = scale(train)
    target = y[train].astype(float)
    first = np.r_[0, np.flatnonzero(np.diff(group[train])) + 1]
    index = (a.cumsum() - 1)[group[train]]
    assert len(first) == a.sum()
    shape = (design.shape[1], target.shape[1])

    def loss(w):
        coef = w.reshape(shape)
        raw = design @ coef
        prob = np.exp(raw)
        den = 1 + np.add.reduceat(prob, first, axis=0)
        val = np.log(den).sum() - (raw * target).sum() + 25 * (coef[1:] ** 2).sum()
        grad = design.T @ (prob / den[index] - target)
        grad[1:] += 50 * coef[1:]
        return val, grad.ravel()

    init = np.zeros(shape)
    init[0] = np.log((target.sum(0) + 1) / len(target))
    out = minimize(loss, init.ravel(), method="L-BFGS-B", jac=True, options=dict(maxiter=150, ftol=1e-8))
    assert out.success, out.message
    p = np.exp(scale(test) @ out.x.reshape(shape))
    return (
        p
        / (1 + np.add.reduceat(p, np.r_[0, np.flatnonzero(np.diff(group[test])) + 1], axis=0))[
            (b.cumsum() - 1)[group[test]]
        ]
    )


TASKS = ("hurt", "kill", "hurt3", "kill3", "hurt_out", "kill_out")


def scores(d, n, z, g, i, forms, y, split):
    r = z["r"]
    held = (r >= n) == (split == "extra")
    answer = y[g] == i[:, None]
    results = {k: np.zeros((len(r), len(TASKS), 6)) for k in forms}
    seen = np.zeros(len(r), int)
    for a, b in sets(d, n, r, split):
        seen[b] += 1
        u = b[g]
        for key, v in forms.items():
            results[key][g[u], :, i[u]] = fit(v, answer, g, a, b)
    np.testing.assert_array_equal(seen, held)
    for key, p in results.items():
        p[:, :, 5] = 1 - p.sum(2)
        assert (p >= 0).all()
        np.testing.assert_allclose(p.sum(2), 1)
        results[key] = p[held]
    return held, results


def report(d, z, y, wait, held, pred, split):
    r = z["r"][held]
    first = z["first"][held]
    truth = np.eye(6)[np.where(y[held] < 0, 5, y[held])]
    rows = []
    for scope, use in dict(
        first=first,
        all=np.ones(len(r), bool),
        clean=first & z["clean"][held],
        collective=first & z["collective"][held],
        multiple_ct=first & z["multiple"][held],
        running=first & z["run"][held],
    ).items():
        diff = setup(d, r[use])
        for t, task in enumerate(TASKS):
            if scope not in ("all", "first") and t >= 2:
                continue
            target = truth[use, t]
            loss = {}
            fixed = {}
            binary = {}
            ref = pred["escape"][use, t, 5]
            for key, p in pred.items():
                v = p[use, t]
                loss[key] = ((v - target) ** 2).sum(1)
                binary[key] = (v[:, 5] - target[:, 5]) ** 2
                same = v.copy()
                same[:, :5] *= ((1 - ref) / v[:, :5].sum(1))[:, None]
                same[:, 5] = ref
                fixed[key] = ((same - target) ** 2).sum(1)
            for key, error in loss.items():
                if (
                    key not in ("chase", "escape", "risk", "distance", "route", "access", "intercept", "lead")
                    and scope != "first"
                ):
                    continue
                if scope not in ("all", "first") and key not in ("chase", "intercept", "access"):
                    continue
                v = pred[key][use, t]
                hit = target[:, 5] == 0
                correct = v[:, :5].argmax(1) == target.argmax(1)
                row = dict(
                    split=split,
                    scope=scope,
                    task=task,
                    model=key,
                    n=use.sum(),
                    rounds=len(set(r[use])),
                    events=hit.sum(),
                    predicted=(1 - v[:, 5]).sum(),
                    correct=correct.sum(),
                    beyond3=(hit & (wait[held][use, t % 2] > 192)).sum(),
                    brier=error.mean(),
                    fixed_brier=fixed[key].mean(),
                    any_brier=binary[key].mean(),
                )
                for ctrl in (
                    ("distance", "risk", "escape", "other_t", "other_ct", "prior")
                    if key == "chase"
                    else ("distance", "risk")
                ):
                    row.update({f"{ctrl}_{k}": val for k, val in diff(loss[ctrl] - error).items()})
                if key in ("route", "access", "intercept", "lead"):
                    for ctrl in ("escape", "route", "access", "swapped", "reverse", "inbound"):
                        row.update({f"{ctrl}_{k}": val for k, val in diff(loss[ctrl] - error).items()})
                if key in ("chase", "intercept", "access"):
                    row.update({f"identity_{k}": val for k, val in diff(fixed["escape"] - fixed[key]).items()})
                    row.update({f"any_{k}": val for k, val in diff(binary["escape"] - binary[key]).items()})
                rows.append(row)
    return rows


def descriptive(d, z, g, i, flags, y, held, pred, split):
    mask = held[g]
    u = (held.cumsum() - 1)[g[mask]]
    actor = i[mask]
    f = {k: v[mask] for k, v in flags.items()}
    first = z["first"][held][u]
    hit = actor[:, None] == y[held][u]
    chase = f["toward"] & f["closing"]
    shift = f["off"]
    scopes = dict(
        every=first,
        closing=first & chase,
        other=first & ~chase,
        off_axis=first & chase & shift,
        shared=first & f["shared"],
        shared_close=first & f["shared"] & chase,
        shared_other=first & f["shared"] & ~chase,
        clean_close=first & chase & z["clean"][held][u],
    )
    # Within the exact same CT-clock, find the closest comparable T
    # who did not close. Require the same current line availability,
    # broadly similar range, and similar risk as estimated out of fold.
    scopes.update(
        exit=first & f["exit"],
        other_exit=first & ~f["exit"] & f["available"],
        route_closing=first & f["advance"] & f["support"],
        route_other=first & ~f["advance"] & f["support"],
    )
    risk = pred["risk"][u, 0, actor]
    left = []
    right = []
    for slot in np.unique(u[first & chase]):
        case = np.flatnonzero((u == slot) & chase)
        ctrl = np.flatnonzero((u == slot) & ~chase)
        if not len(ctrl):
            continue
        a, b = np.meshgrid(case, ctrl)
        delta = abs(f["gap"][a] - f["gap"][b])
        gap = abs(risk[a] - risk[b])
        valid = (f["visible"][a] == f["visible"][b]) & (gap <= 0.08) & (delta <= 450)
        if not valid.any():
            continue
        choice = np.where(valid, gap / 0.04 + delta / 250, np.inf).argmin()
        left.append(a.flat[choice])
        right.append(b.flat[choice])
    scopes["matched"] = np.array(left, int)
    scopes["comparison"] = np.array(right, int)
    rows = []
    for scope, q in scopes.items():
        if not len(u[q]):
            continue
        row = dict(
            split=split,
            scope=scope,
            task="pair",
            model="observed",
            n=len(u[q]),
            rounds=len(set(z["r"][held][u[q]])),
            range_mean=f["gap"][q].mean(),
            visible=f["visible"][q].sum(),
            predicted=risk[q].sum(),
            **dict(zip(TASKS, hit[q].sum(0), strict=True)),
        )
        if scope == "matched":
            diff = setup(d, z["r"][held][u[q]])
            for t, name in enumerate(TASKS[:2]):
                gap = hit[left, t].astype(float) - hit[right, t]
                row.update({f"{name}_{k}": val for k, val in diff(gap).items()})
        rows.append(row)
    return rows


def exits(d, z, g, i, flags, y, held, pred, split):
    """Matched pair audit. None of the matches are used in a fit.

    Compare two opposing Ts at the same CT and cutoff. One can approach
    an outward nav center with a travel deficit <237 units, while the
    other cannot. Require matching current clear-ray flags. Check whether
    the apparent advantage survives increasingly strict route matching.
    """
    mask = held[g]
    group = (held.cumsum() - 1)[g[mask]]
    actor = i[mask]
    f = {k: v[mask] for k, v in flags.items()}
    good = f["available"] & f["support"]
    exposed = f["exit"]
    risk = pred["risk"][group, 0, actor]
    hit = actor[:, None] == y[held][group]
    r = z["r"][held][group]
    j = z["j"][held][group]
    tick = z["tick"][held][group]
    boundary = z["first"][held][group]
    rows = []
    for name, max_gap, max_route in (("line", 450, None), ("route", 450, 675), ("tight", 200, 300)):
        left = []
        right = []
        for clock in np.unique(group[good & exposed]):
            a = np.flatnonzero((group == clock) & exposed & good)
            b = np.flatnonzero((group == clock) & ~exposed & good)
            if not len(b):
                continue
            u, v = np.meshgrid(a, b)
            line = abs(f["gap"][u] - f["gap"][v])
            route = abs(f["route"][u] - f["route"][v])
            ok = (line <= max_gap) & (f["visible"][u] == f["visible"][v])
            cost = line.copy()
            if max_route is not None:
                ok &= route <= max_route
                cost += route
            if not ok.any():
                continue
            chosen = np.where(ok, cost, np.inf).argmin()
            left.append(u.flat[chosen])
            right.append(v.flat[chosen])
        left, right = np.array(left, int), np.array(right, int)
        order = np.lexsort((tick[left], j[left], r[left]))
        first = order[np.unique(r[left[order]] * 10 + j[left[order]], return_index=True)[1]]
        for scope, select in (("onset", boundary[left]), ("once", first), ("every", np.arange(len(left)))):
            case, ctrl = left[select], right[select]
            if not len(case):
                continue
            assert (group[case] == group[ctrl]).all() and (actor[case] != actor[ctrl]).all()
            diff = setup(d, r[case])
            row = dict(
                split=split,
                scope=f"exit_{scope}",
                task="match",
                model=name,
                n=len(case),
                rounds=len(set(r[case])),
                range_mean=f["gap"][case].mean(),
                alt_range=f["gap"][ctrl].mean(),
                route_mean=f["route"][case].mean(),
                alt_route=f["route"][ctrl].mean(),
                predicted=risk[case].sum(),
                alt_risk=risk[ctrl].sum(),
            )
            for t, task in enumerate(TASKS[:2]):
                gap = hit[case, t].astype(float) - hit[ctrl, t]
                row[task] = hit[case, t].sum()
                row[f"alt_{task}"] = hit[ctrl, t].sum()
                row.update({f"{task}_{k}": val for k, val in diff(gap).items()})
            rows.append(row)
    return rows


def follow(d, n, z, y, wait, g, i, flags):
    """Label-only audit of who closed the gap prior to a first hit.

    At each CT's first withdrawal, follow through the frame immediately
    before the first future firearm injury from a T, if observed. Average
    the two possible orders of moving T and CT endpoints. Their signed
    contributions sum to the total decrease in separation. This compares
    positions, not causes or intent. No such measurements enter a fit.
    """
    from fuseclock16 import rounds

    candidates = z["first"] & (y[:, 0] >= 0)
    rec = []
    outside = np.zeros(len(z["r"]), int)
    for r, start, site, x, _ in rounds(d):
        # Competing endpoint. Never drop a CT based on a future return.
        # A hit on the return tick counts as the defender was outside
        # through the preceding frame. Dead bodies do not count as returns.
        for k in np.flatnonzero(z["r"] == r):
            t = int(z["age"][k] * 64)
            j = z["j"][k]
            post = x[t + 1 :, j]
            home = norm(x[0, j, 2:5] - site)
            crossed = (post[:, 0] > 0) & (norm(post[:, 2:5] - site) <= home)
            outside[k] = np.argmax(crossed) + 1 if crossed.any() else 9998
        for k in np.flatnonzero(candidates & (z["r"] == r)):
            a = int(z["age"][k] * 64)
            end = a + wait[k, 0] - 1
            left, right = y[k, 0], z["j"][k]
            assert start + a == z["tick"][k] and a <= end < len(x) - 1
            assert (x[[a, end]][:, [left, right], 0] > 0).all()
            track = x[a : end + 1, right]
            dist = norm(track[:, 2:5] - site)
            initial = norm(x[0, right, 2:5] - site)
            assert np.isclose(dist[0] - initial, z["delta"][k], atol=0.01)
            index = np.searchsorted(g * 10 + i, k * 10 + left)
            assert g[index] == k and i[index] == left
            p, q = x[a, [left, right], 2:5]
            u, v = x[end, [left, right], 2:5]
            total = norm(p - q) - norm(u - v)
            t = 0.5 * (norm(p - q) - norm(u - q) + norm(p - v) - norm(u - v))
            ct = total - t
            rec.append(
                dict(
                    split="maps" if r < n else "extra",
                    r=r,
                    age=z["age"][k],
                    delay=wait[k, 0] / 64,
                    clean=z["clean"][k],
                    collective=z["collective"][k],
                    exit=flags["exit"][index],
                    approach=flags["closing"][index] and flags["toward"][index],
                    returned=(dist[track[:, 0] > 0] <= initial).any(),
                    stays_out=(dist[track[:, 0] > 0] > initial + 200).all(),
                    t_leads=(total > 100 and t > ct),
                    ct_leads=(total > 100 and ct > t),
                    opening=norm(p - q),
                    at_hit=norm(u - v),
                    t_gap=t,
                    ct_gap=ct,
                )
            )
    assert len(rec) == candidates.sum()
    rows = []
    for split, data in pd.DataFrame(rec).groupby("split"):
        for tag, a in dict(
            all=data,
            clean=data[data.clean],
            collective=data[data.collective],
            exit=data[data.exit],
            approach=data[data.approach],
            not_returned=data[~data.returned],
        ).items():
            if a.empty:
                continue
            rows.append(
                dict(
                    split=split,
                    scope=tag,
                    task="pre_hit",
                    model="observed",
                    n=len(a),
                    rounds=a.r.nunique(),
                    returned=a.returned.sum(),
                    stays_out=a.stays_out.sum(),
                    t_leads=a.t_leads.sum(),
                    ct_leads=a.ct_leads.sum(),
                    median_lag=a.delay.median(),
                    range_mean=a.opening.mean(),
                    before_hit=a.at_hit.mean(),
                    t_contribution=a.t_gap.mean(),
                    ct_contribution=a.ct_gap.mean(),
                )
            )
    assert (outside > 0).all()
    return rows, outside


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    b, z = load()
    y, wait = outcomes(b, z)
    g, i, forms, flags = design(b, z)
    forms, flags = paths(d, b, z, g, i, forms, flags)
    rows, outside = follow(d, n, z, y, wait, g, i, flags)
    y = np.c_[y, np.where(wait <= outside[:, None], y[:, :2], -1)]
    for split in ("maps", "teams", "extra"):
        held, pred = scores(d, n, z, g, i, forms, y, split)
        rows.extend(report(d, z, y, wait, held, pred, split))
        rows.extend(descriptive(d, z, g, i, flags, y, held, pred, split))
        if split != "teams":
            rows.extend(exits(d, z, g, i, flags, y, held, pred, split))
        np.savez_compressed(
            OUT / f"fusehunt-{split}-local.npz",
            **{k: v[held] for k, v in z.items()},
            tasks=TASKS,
            actor=y[held],
            wait=wait[held],
            **pred,
        )
        print(split, held.sum(), flush=True)
    out = pd.DataFrame(rows)
    out.round(6).to_csv(OUT / "fusehunt.csv", index=False)
    print(out.query("scope=='first' and model=='chase'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
