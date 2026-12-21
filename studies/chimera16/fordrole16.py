"""Forecast the next opposing gun kill after an observed kill. Development only.

Evaluate every directed living pair at the deltarole16 clock. The observed kill is
the first in a sampled preplant interval, possibly after earlier round deaths.
Intervening non-firearm deaths are allowed. The first opposing firearm death
tick determines the next killer and victim. Simultaneous kills count as no
unique answer. The alert must precede the correct event by 64 to 192 ticks.
An earlier kill preempts a later qualifying one. Retain all short rounds.

Blind means the original fixed shooter/helper pair had no current clear ray
and no clear forward probe from deltarole. It does not condition on a later
sighting or on other opponents. Quiet further requires no clear ray between any two living opponents.
Use these as spectator geometry proxies. No actual sight, hearing, intent
or causal influence is established. The opportunity labels use approximate
static geometry and active smoke at forecast time only.

Static uses team roles, resources, recent emissions, aim, motion and
current rays. Forward moves the target or both players at clipped speed
to 0.25, 0.75 and 1.5 seconds with heading fixed. Reverse flips velocity.
Swing adds hypothetical target strafes in both directions out to 48 and
144 units. Stop on head or torso obstruction. Peer assigns these lateral
possibilities to the next living players on the same teams. Each softmax
allows a single directed pair and timing or no unique next gun kill.
Hazard fits the second bin conditional on getting through the first,
then multiplies by forecast survival. Temper tests a fixed 0.85 power
on identities within each time bin while holding bin probabilities fixed.

Original locks the pair. Fixed is the same call from the shooter's
perspective. Opponent can replace the helper. Pair is unrestricted.
Player picks one participant, exact calls both names and their roles.
Third requires a named third player to kill the shooter. Replaced counts
an unnamed third player shooting either member. Top K ranks held cases,
above20 applies a 20 percent threshold. Switched, gained and lost compare
to the locked pair on the identical alerts. Series intervals resample
held predictions with reranking for selected top-100 contrasts. These
development studies share data. No independent replication is implied.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from deltarole16 import OFF
from estuaryrole16 import core
from gapliveview16 import flash_estimate
from history16 import OUT, development, load_forecasts
from scipy.optimize import minimize
from tidetail16 import intervals
from volleyfirst16 import folds

CACHE = OUT / "fordrole-local.npz"
MODELS = ("static", "forward", "reverse", "swing", "hazard", "peer")


def first(d, t):
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[t["r"]]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    n = len(key)
    y = np.full((n, 3), -1, int)
    y[:, 0] = 999
    tie = np.zeros(n, bool)
    for q, (anchor, tick) in enumerate(zip(key, t["tick"], strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [anchor, anchor + 1])
        _, stamp, actor, victim, gun, kind, _ = log[lo:hi].T
        active = (
            (stamp > tick)
            & (stamp <= tick + 192)
            & (kind == 1)
            & (actor >= 0)
            & (victim >= 0)
            & (gun == 1)
            & (actor // 5 != victim // 5)
        )
        idx = np.flatnonzero(active)
        if len(idx):
            earliest = idx[stamp[idx] == stamp[idx[0]]]
            if len(earliest) == 1:
                e = earliest.item()
                y[q] = [stamp[e] - tick, actor[e], victim[e]]
            else:
                tie[q] = True
    return dict(kill=y[:, 0], shooter=y[:, 1], victim=y[:, 2], tie=tie)


def grid():
    from sight16 import TriangleMesh, clear, rtcore_scene
    from startcover16 import clouds, obscured

    d = development()[0]
    t = core()
    labels = first(d, t)
    x = t["x"]
    n = len(x)
    now = x[:, -1]
    live = now[:, :, 5] > 0
    alive = live[:, :, None] & live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10)[None, :] // 5)
    r, i, j = np.where(alive)
    seen = np.flatnonzero(labels["kill"] < 999)
    assert alive[seen, labels["shooter"][seen], labels["victim"][seen]].all()
    k, h = t["s"], t["ally"]
    pick = np.arange(n)
    blind = ~(t["history"][:, -1, :, 0].any(1) | t["probe"][:, 0, :, :, :, 0].any((1, 2, 3)))
    meta = d.iloc[t["r"]].reset_index(drop=True).assign(seconds=t["clock"])
    fog = clouds(meta)
    eye = now[:, :, :3].copy()
    body = eye.copy()
    eye[:, :, 2] += 64 - 18 * now[:, :, 11]
    body[:, :, 2] += 45 - 14 * now[:, :, 11]
    yaw, pitch = np.deg2rad(now[:, :, 3:5]).transpose(2, 0, 1)
    aim = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    velocity = (now[:, :, :3] - x[:, 3, :, :3]) * 0.5
    velocity[:, :, 2] = 0
    velocity *= np.minimum(1, 31.25 / np.linalg.norm(velocity, axis=2, keepdims=True).clip(1))
    left = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], 2) * 24
    current = np.zeros_like(alive)
    # [edges, path, snapshot, only one moves / both, clear and aim]
    paths = np.zeros((len(i), 4, 3, 2, 2), "f")
    for name, rows in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        ix = np.flatnonzero(np.isin(r, rows))
        z, a, b = r[ix], i[ix], j[ix]
        eye0 = eye[z, a]
        head = eye[z, b]
        chest = body[z, b]
        direction = aim[z, a]

        def measure(src, dest, z=z, head=head, chest=chest, direction=direction, ix=ix, scene=scene):
            blocked = obscured(fog, z, src, chest + dest)
            view = (clear(scene, src, head + dest) | clear(scene, src, chest + dest)) & ~blocked
            gap = chest + dest - src
            cosine = (gap * direction).sum(1) / np.linalg.norm(gap, axis=1).clip(1)
            return np.c_[view, view * np.exp(-np.rad2deg(np.arccos(cosine.clip(-1, 1))) / 15)]

        current[z, a, b] = measure(eye0, 0)[:, 0]
        for s, stride in enumerate([velocity, -velocity, left, -left]):
            shift = np.zeros_like(stride)
            active = np.zeros_like(live)
            active[rows] = live[rows] & (np.linalg.norm(stride[rows], axis=2) > 0)
            for step in range(1, 13):
                for origin in (eye, body):
                    if active.any():
                        src = (origin + shift)[active]
                        active[active] = clear(scene, src, src + stride[active])
                shift[active] += stride[active]
                if step in (2, 6, 12):
                    u = (2, 6, 12).index(step)
                    paths[ix, s, u, 0] = measure(eye0, shift[z, b])
                    if s < 2:
                        paths[ix, s, u, 1] = measure(eye0 + shift[z, a], shift[z, b])
                if s >= 2 and step == 6:
                    break
        del scene, mesh, tri
        print(name, len(ix), flush=True)
    np.testing.assert_array_equal(current[pick, k, h], t["history"][:, -1, 0, 0])
    np.testing.assert_array_equal(current[pick, h, k], t["history"][:, -1, 1, 0])
    print("unique", len(seen), "ties", labels["tie"].sum(), "blind", blind.sum(), flush=True)
    np.savez_compressed(CACHE, r=t["r"], **labels, blind=blind, current=current, u=r, i=i, j=j, paths=paths)


def read():
    with np.load(CACHE) as f:
        return dict(f)


def features(t, z):
    r, i, j = z["u"], z["i"], z["j"]
    opposite = np.full(z["current"].shape, -1, int)
    opposite[r, i, j] = np.arange(len(r))
    rev = opposite[r, j, i]
    assert np.all(rev >= 0)
    x = t["x"]
    now = x[:, -1]
    rows = np.arange(len(now))
    loc = now[:, :, :3].copy()
    loc[:, :, 2] += 45 - 14 * now[:, :, 11]
    eye = loc.copy()
    eye[:, :, 2] += 19 - 4 * now[:, :, 11]
    gap = loc[r, j] - eye[r, i]
    distance = np.linalg.norm(gap, axis=1)
    phi, theta = np.deg2rad(now[:, :, 3:5]).transpose(2, 0, 1)
    view = np.stack([np.cos(phi) * np.cos(theta), np.sin(phi) * np.cos(theta), -np.sin(theta)], 2)
    cosine = (view[r, i] * gap).sum(1) / distance.clip(1)
    angle = np.rad2deg(np.arccos(cosine.clip(-1, 1)))
    aim = np.exp(-angle / 18)
    sight = z["current"][r, i, j]
    veiled = t["smoke"][r, i, j]
    carrier = now[:, :, 15]
    hp = now[:, :, 5] / 100
    gear = now[:, :, 7] / 4500
    sniper = now[:, :, 19]
    flash = flash_estimate(x[..., 14], -OFF)[:, -1].clip(0, 1)
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0) & (flash < 0.1)
    hit = np.clip(t["cues"][:, 1, :, 3], 0, 1)
    fired = np.clip(t["cues"][:, 1, :, 0], 0, 1)
    foot = np.clip(t["cues"][:, 1, :, 1], 0, 1)
    velocity = now[:, :, :3] - x[:, 3, :, :3]
    speed = np.linalg.norm(velocity, axis=2) / 60
    focus = (velocity[r, i] * gap).sum(1) / distance.clip(1) / 60
    # Was this player covering the original victim's location?
    dead = x[rows, -2, t["v"], :3]
    near_dead = np.exp(-np.linalg.norm(dead[:, None] - now[:, :, :3], axis=2) / 400)
    victim_team = i // 5 == t["v"][r] // 5
    source = i == t["s"][r]
    dest = j == t["s"][r]
    dist = np.exp(-distance / 650)
    level = np.exp(-np.abs(gap[:, 2]) / 100)
    nearest = np.zeros(hp.shape)
    np.maximum.at(nearest, (r, i), dist)
    activity = np.c_[
        source,
        dest,
        victim_team,
        i == t["ally"][r],
        j == t["ally"][r],
        t["clock"][r] / 100,
        now[r, i, 13],
        dist,
        dist**2,
        level,
        level * dist,
        dist - nearest[r, i],
        dist - nearest[r, j],
        near_dead[r, i],
        near_dead[r, j],
        aim,
        aim[rev],
        aim * aim[rev],
        angle / 100,
        angle[rev] / 100,
        sight,
        sight[rev],
        sight * aim,
        sight[rev] * aim[rev],
        veiled,
        veiled[rev],
        focus,
        focus[rev],
    ]
    paired = np.column_stack(
        [u[r, k] for u in [hp, gear, sniper, flash, ready, hit, fired, foot, speed, carrier] for k in (i, j)]
    )

    def motion(p):
        obs = p[..., 0]
        aligned = p[..., 1]
        still = obs[:, :, 0].max(1)
        both = obs[:, :, 1].max(1)
        anyline = obs.max((1, 2))
        weight = aligned.max((1, 2))
        immediate = obs[:, 0].max(1)
        early = obs[:, :2].max((1, 2))
        # Competition from another opponent for each of these players.
        exposure = np.zeros(hp.shape)
        np.add.at(exposure, (r, j), (0.25 * anyline + 0.75 * weight))
        extra = exposure[r, j] - (0.25 * anyline + 0.75 * weight)
        return [still, both, weight, immediate, early, extra]

    def cross(p):
        return np.column_stack([u[k] for u in motion(p) for k in (np.arange(len(i)), rev)])

    a = z["paths"]
    front = cross(a[:, 0])
    back = cross(a[:, 1])
    lateral = a[:, 2:, :2, 0]
    can = lateral[:, :, :, 0].max((1, 2))
    lock = lateral[:, :, :, 1].max((1, 2))
    fast = lateral[:, :, 0, 0].max(1)
    swing = np.column_stack([u[k] for u in [can, lock, fast] for k in (np.arange(len(i)), rev)])
    base = np.c_[np.ones(len(r)), activity, paired].astype(float)
    full = np.c_[base, front]
    from gapfresh16 import rotate

    swap = rotate(hp > 0)
    wrong = opposite[r, swap[r, i], swap[r, j]]
    np.testing.assert_array_equal(np.sort(wrong), np.arange(len(wrong)))
    return dict(
        static=base, forward=full, reverse=np.c_[base, back], swing=np.c_[full, swing], peer=np.c_[full, swing[wrong]]
    )


def solve(a, b, u, x, y, independent):
    # Two competing clocks times every live directed pair, with the residual
    # category (no unique next kill) fixed at a log score of zero.
    tr = a[u]
    ids = u[tr]
    rows = np.flatnonzero(b[u])
    h = x[tr]
    f = x[rows]
    mean = h.mean(0)
    mean[0] = 0
    scale = np.maximum(0.2, h.std(0))
    scale[0] = 1
    h = (h - mean) / scale
    f = (f - mean) / scale
    rate = y[tr]
    pos = rate.sum(0)
    target = h.T @ rate
    offset = np.log(pos / ((a.sum() - pos.sum()) * len(ids) / a.sum()))
    if independent:
        survived = np.bincount(ids, weights=rate[:, 0], minlength=len(a)) == 0
        offset[0] = np.log(pos[0] / ((a.sum() - pos[0]) * len(ids) / a.sum()))

    def objective(w):
        beta = w.reshape(-1, 2)
        odds = np.exp(np.minimum(500, h @ beta + offset))
        if independent:
            odds[~survived[ids], 1] = 0
            denom = 1 + np.column_stack([np.bincount(ids, weights=v, minlength=len(a)) for v in odds.T])
            pred = odds / denom[ids]
        else:
            denom = 1 + np.bincount(ids, weights=odds[:, 0] + odds[:, 1], minlength=len(a))
            pred = odds / denom[ids, None]
        value = np.log(denom).sum() - np.sum(target * beta) + 30 * (beta * beta).sum()
        grad = h.T @ pred - target + 60 * beta
        return value, grad.ravel()

    opt = minimize(
        objective, np.zeros(2 * h.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=210, ftol=2e-8)
    )
    assert opt.success, opt.message
    score = np.exp(f @ opt.x.reshape(-1, 2) + offset)
    if independent:
        denom = 1 + np.column_stack([np.bincount(u[rows], weights=v, minlength=len(b)) for v in score.T])
        # Arrival at the second checkpoint requires predicted first-bin survival.
        denom[:, 1] *= denom[:, 0]
        return rows, score / denom[u[rows]], opt.nit
    denom = 1 + np.bincount(u[rows], weights=score[:, 0] + score[:, 1], minlength=len(b))
    return rows, score / denom[u[rows], None], opt.nit


def fit(model, split):
    import time

    d = development()[0]
    z = read()
    t = core()
    r, i, j = z["u"], z["i"], z["j"]
    x = features(t, z)["swing" if model == "hazard" else model]
    same = (z["shooter"][r] == i) & (z["victim"][r] == j)
    y = np.c_[same & (z["kill"][r] < 64), same & (z["kill"][r] >= 64)].astype(float)
    assert y.sum() == (z["kill"] <= 192).sum()
    use, groups = folds(d, z["r"], len(load_forecasts()[0]), split)
    seen = np.zeros(len(use), int)
    out = np.zeros((len(use), 2, 10, 10))
    start = time.perf_counter()
    for k, (a, b) in enumerate(groups):
        assert not np.any(a & b)
        seen[b] += 1
        idx, p, it = solve(a, b, r, x, y, model == "hazard")
        out[r[idx], :, i[idx], j[idx]] = p
        if k % 10 == 0:
            print(split, model, k, it, time.perf_counter() - start, flush=True)
    np.testing.assert_array_equal(seen, use.astype(int))
    assert ((out[use].sum((1, 2, 3)) < 1) & (out[use].sum((1, 2, 3)) > 0)).all()
    path = OUT / f"fordrole-{model}-{split}-local.npz"
    temp = path.with_suffix(".new.npz")
    np.savez_compressed(temp, r=z["r"][use], p=out[use])
    temp.replace(path)


def load(split, z):
    path = OUT / f"fordrole-{split}-local.npz"
    models = {}
    ref = None
    for model in MODELS:
        with np.load(OUT / f"fordrole-{model}-{split}-local.npz") as f:
            r = f["r"]
            if ref is not None:
                np.testing.assert_array_equal(r, ref)
            else:
                ref = r
            models[model] = f["p"]
    pos = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(z["r"][pos], r)
    # Flatten conditional identities while preserving both timing totals.
    base = models["swing"]
    flat = base**0.85
    models["temper"] = flat * (base.sum((2, 3)) / flat.sum((2, 3)))[:, :, None, None]
    temp = path.with_suffix(".new.npz")
    np.savez_compressed(temp, r=r, **{"q_" + k: v for k, v in models.items()})
    temp.replace(path)
    return r, pos, models


def matrix(local):
    n = len(local["kill"])
    y = np.zeros((n, 2, 10, 10))
    e = np.flatnonzero(local["kill"] <= 192)
    y[e, (local["kill"][e] >= 64).astype(int), local["shooter"][e], local["victim"][e]] = 1
    return y


def groups(t):
    k = t["s"][:, None, None]
    a = t["ally"][:, None, None]
    u = np.arange(10)[None, :, None]
    v = np.arange(10)[None, None, :]
    trade = (u == a) & (v == k)
    repeat = (u == k) & (v == a)
    other_kill = (u != k) & (u != a)
    off = other_kill & (v != k) & (v != a)
    classes = [
        trade,
        repeat,
        (v == k) & other_kill,
        (v == a) & other_kill,
        (u == k) & (v != a) & (v != k),
        (u == a) & (v != k) & (v != a),
        off,
    ]
    assert np.all(np.stack(classes, axis=3).sum(3)[:, ~np.eye(10, dtype=bool)] == 1)
    return np.stack(classes, axis=3).reshape(len(k), 100, 7).astype(float)


def policies(p, g, s, h):
    # Candidate scores for the same first firearm death in the late bin.
    n = len(p)
    late = p[:, 1]
    inc = late + late.swapaxes(1, 2)
    anypair = inc[:, :5, 5:].reshape(n, 25)
    direct = np.arange(n)
    role = (late.reshape(n, 1, 100) @ g)[:, 0]
    options = inc[direct, s]
    fixed = np.zeros_like(options)
    fixed[direct, h] = options[direct, h]
    attackers = late[direct, :, s]
    third = attackers.copy()
    third[direct, h] = 0
    pairid = np.minimum(s, h) * 5 + np.maximum(s, h) - 5
    tight = np.zeros_like(anypair)
    tight[direct, pairid] = anypair[direct, pairid]
    return dict(
        pair=anypair,
        exact=late.reshape(n, 100),
        shooter=late.sum(2),
        player=inc.sum(2),
        opponent=options,
        fixed=fixed,
        third=third,
        revenge=attackers,
        replaced=role[:, 2:4].sum(1, keepdims=True),
        roles=role,
        original=tight,
    )


def losses(p, y, g):
    q = p[:, 1]
    u = y[:, 1]
    n = len(q)
    agg = q + q.transpose(0, 2, 1)
    actual = u + u.transpose(0, 2, 1)
    role = (q.reshape(n, 1, 100) @ g)[:, 0]
    target = (u.reshape(n, 1, 100) @ g)[:, 0]

    def brier(a, b):
        d = (a - b).reshape(n, -1)
        return (d * d).sum(1) + d.sum(1) ** 2

    mass = p.sum((1, 2, 3))
    non = y.sum((1, 2, 3)) == 0
    pick = (p * y).sum((1, 2, 3))
    return dict(
        nll=-np.log(np.where(non, 1 - mass, pick).clip(min=1e-15)),
        all_events=brier(p, y),
        directed=brier(q, u),
        pair=brier(agg[:, :5, 5:], actual[:, :5, 5:]),
        player=((agg.sum(1) - actual.sum(1)) ** 2).sum(1),
        shooter=brier(q.sum(2), u.sum(2)),
        roles=brier(role, target),
        late=(q.sum((1, 2)) - u.sum((1, 2))) ** 2,
        competing=(role[:, 2:4].sum(1) - target[:, 2:4].sum(1)) ** 2,
        original=(role[:, :2].sum(1) - target[:, :2].sum(1)) ** 2,
    )


def summary(split, d, z, t):
    from estuaryrole16 import rank_band

    r, idx, models = load(split, z)
    subset = d.iloc[r].reset_index(drop=True)
    local = {k: z[k][idx] for k in ["kill", "shooter", "victim", "tie", "blind", "current"]}
    obs = {k: t[k][idx] for k in ["s", "ally", "tick"]}
    y = matrix(local)
    g = groups(obs)
    n = len(y)
    blind = local["blind"]
    quiet = blind & ~local["current"].any((1, 2))
    scopes = dict(all=np.ones(n, bool), blind=blind, quiet=quiet)
    roles = y.reshape(n, 2, 100) @ g
    labels = ("trade", "repeat", "other_trade", "other_repeat", "new_repeat", "helper_elsewhere", "elsewhere")
    rows = []
    hit = local["kill"]
    win = subset.win.to_numpy() == (obs["s"] < 5)
    compare = [
        ("static", "forward"),
        ("reverse", "forward"),
        ("forward", "swing"),
        ("static", "swing"),
        ("swing", "temper"),
        ("swing", "hazard"),
        ("peer", "swing"),
    ]
    bank = {name: losses(p, y, g) for name, p in models.items()}
    for scope, mask in scopes.items():
        w = np.ones(mask.sum()) / mask.sum()
        for k, title in enumerate(labels):
            timely = roles[:, 1, k] > 0
            before = roles[:, 0, k] > 0
            sel = mask & timely
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    task="observed",
                    model=title,
                    n=mask.sum(),
                    positive=sel.sum(),
                    too_soon=(mask & before).sum(),
                    rate=sel.sum() / mask.sum(),
                    round_win=win[sel].mean() if sel.any() else np.nan,
                )
            )
        checks = [(a, b, key) for a, b in compare for key in bank[a]]
        before = np.column_stack([bank[a][key][mask] for a, b, key in checks])
        after = np.column_stack([bank[b][key][mask] for a, b, key in checks])
        report = intervals(subset.iloc[mask], w, before - after)
        report.update(base=w @ before, score=w @ after, gain=w @ (before - after))
        for k, (a, b, key) in enumerate(checks):
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    task=key,
                    ref=a,
                    model=b,
                    n=mask.sum(),
                    **{col: v[k] for col, v in report.items()},
                )
            )
    if split != "strict":
        return rows
    s, h = obs["s"], obs["ally"]
    truth = policies(y, g, s, h)
    eligible = (hit >= 64) & (hit <= 192)
    predicted = {key: policies(p, g, s, h) for key, p in models.items()}
    for scope, mask in scopes.items():
        chosen = np.flatnonzero(mask)
        sub = subset.iloc[chosen]
        checks = {}
        for key in (
            "original",
            "pair",
            "exact",
            "shooter",
            "player",
            "fixed",
            "opponent",
            "third",
            "revenge",
            "replaced",
        ):
            if key in ("original", "fixed", "third", "revenge", "replaced") and scope == "quiet":
                continue
            for name, view in predicted.items():
                if name == "reverse" and scope != "blind":
                    continue
                scores = view[key]
                alarm = scores.argmax(1)
                pred = scores.max(1)
                outcome = truth[key][np.arange(n), alarm] > 0
                order = np.argsort(-pred[chosen], kind="stable")
                checks[key, name] = (order, outcome[chosen])
                criteria = [("top100", chosen[order[:100]])]
                if scope in ("all", "blind"):
                    criteria.append(("top300", chosen[order[:300]]))
                    valid = chosen[pred[chosen] >= 0.20]
                    criteria.append(("above20", valid))
                for volume, sel in criteria:
                    if len(sel) == 0:
                        continue
                    ok = outcome[sel]
                    calls = dict(
                        split=split,
                        scope=scope,
                        task=key,
                        model=name,
                        volume=volume,
                        n=len(sel),
                        positive=ok.sum(),
                        rate=ok.mean(),
                        forecast=pred[sel].mean(),
                        median_lead=np.median(hit[sel][ok]) / 64 if ok.any() else np.nan,
                        too_soon=(hit[sel] < 64).sum(),
                        no_event=(hit[sel] > 192).sum(),
                        wrong=(eligible[sel] & ~ok).sum(),
                        tie=local["tie"][sel].sum(),
                        off_pair=(ok & (roles[sel, 1, :2].sum(1) == 0)).sum(),
                    )
                    if key in ("pair", "opponent"):
                        lock = np.minimum(s, h) * 5 + np.maximum(s, h) - 5 if key == "pair" else h
                        changed = alarm[sel] != lock[sel]
                        locked = roles[sel, 1, :2].sum(1) > 0
                        calls.update(
                            switched=changed.sum(),
                            gained=(changed & ok).sum(),
                            lost=(changed & locked).sum(),
                            fixed_hits=locked.sum(),
                        )
                        assert calls["positive"] == calls["fixed_hits"] + calls["gained"] - calls["lost"]
                    assert calls["positive"] + calls["too_soon"] + calls["no_event"] + calls["wrong"] == len(sel)
                    if (
                        volume == "top100"
                        and name == "swing"
                        and scope in ("all", "blind")
                        and key in ("pair", "opponent", "exact", "player", "shooter", "third")
                    ):
                        ref = {"pair": "original", "opponent": "fixed"}.get(key, key)
                        baseline = "swing" if key != ref else "static"
                        reference = checks[ref, baseline]
                        lo, hi = rank_band(sub, order, outcome[chosen], reference, 100)
                        calls.update(
                            ref=baseline + "_" + ref,
                            gain=ok.mean() - reference[1][reference[0][:100]].mean(),
                            series_low=lo,
                            series_high=hi,
                        )
                    rows.append(calls)
    return rows


def score():
    d = development()[0]
    t = core()
    z = read()
    np.testing.assert_array_equal(t["r"], z["r"])
    out = pd.DataFrame([row for split in ("strict", "maps", "teams", "extra") for row in summary(split, d, z, t)])
    out.to_csv(OUT / "fordrole.csv", index=False, float_format="%.10f")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--split", choices=("strict", "maps", "teams", "extra"))
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.grid:
        grid()
    elif args.model:
        for split in (args.split,) if args.split else ("strict", "maps", "teams", "extra"):
            fit(args.model, split)
    elif args.score:
        score()
    else:
        grid()
        for split in ("strict", "maps", "teams", "extra"):
            for model in MODELS:
                fit(model, split)
        score()


if __name__ == "__main__":
    main()
