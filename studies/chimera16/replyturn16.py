"""Trade or repeat by two seconds after an observed opposing firearm kill?

Development only. Start from gaplivecache's first unique opposing death
within three seconds of each sampled anchor, including later round stages.
These are distinct deaths, not an exhaustive sample of all kills. Use only
firearm kills with a surviving ally of the victim. Forecast at the death
tick. The race ends at the first firearm death between killer and any such
helper in +1..128 ticks, regardless of other kills. Multiple first edges or
round end without a qualifying edge count as neither. The label horizon is
anchored to the death and does not shrink for later event times.

Geometry, combat and fire through tick zero are spectator estimates.
Cue responses use the most recent 8 Hz bin at ages 16..47 ticks with a
killer gunshot, step in estimated radius, sampled possible sight of the
killer, or damage by the killer to the helper. Measure from the pose just
before the bin through 24 ticks later. Prior ends at the earlier pose.
Wrong substitutes live teammates' headings and displacement, keeping
the original bearing. Competing threats describe other living opponents.
State includes present bilateral geometry, aim, resources and possible
sight. Marker adds access to the victim's last position. Sideways tests
fixed lateral probes relative to the killer. Access combines both. Walk
projects the helper's recent quarter-second motion out to one second,
compared with reverse, lagged or cyclically reassigned motion. Trigger
adds cue-aligned movement and aim changes. Open_lane flags a projected
line without a current clear ray. Vacancy means a projected line plus
at least 70 units of horizontal approach to a visible victim marker.
Probe paths omit changes in smoke and the killer's movement.

Joint sums squared errors over two directions per helper and a null.
Side collapses helpers. Balance scores the signed trade-minus-repeat.
Gain is Brier reduction. For call and helper rows, score and base are
observed and predicted frequencies, gain their difference. Calls name
one helper per role above threshold per death. Half and one count hits
with >=0.5s and >=1s lead. Quiet additionally requires no helper fire in
ticks +1..31. No event establishes what was perceived or intended. Each fold excludes
both teams, event and map. Series intervals freeze held predictions.
"""

import numpy as np
import pandas as pd
from exactbridge16 import partners
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from rotateroute16 import bootstrap
from scipy.optimize import minimize


def load(d):
    with np.load(OUT / "gaplivecache-local.npz") as f:
        z = dict(f)
    with np.load(OUT / "gapliveview-local.npz") as f:
        v = dict(f)
    np.testing.assert_array_equal(z["r"], v["r"])
    t = z["tick"]
    r = z["r"]
    keys = d.groupby(["series", "demo", "round"]).seconds.transform(lambda a: a.index.min()).to_numpy()[r]
    assert len(set(zip(keys, t, strict=True))) == len(r)
    log = np.load(OUT / "popfire-local.npz")["events"]
    n = len(r)
    killer = np.full(n, -1)
    victim = killer.copy()
    firearm = np.zeros(n, bool)
    wait = np.full(n, 999)
    choice = np.zeros((n, 10, 2), bool)
    damage = np.zeros((n, 10, 2), bool)
    hit = np.zeros((n, 8, 10), bool)
    firstfire = np.full((n, 10), 999)
    tied = np.zeros(n, bool)
    for q, key in enumerate(keys):
        s, e = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, a, b, g, kind, hp = log[s:e].T
        lag = tick - t[q]
        (k,) = np.flatnonzero((kind == 1) & (lag == 0))
        i = killer[q] = a[k]
        j = victim[q] = b[k]
        assert i >= 0 and j >= 0 and i // 5 != j // 5
        firearm[q] = g[k] == 1
        prior = (kind == 0) & (hp > 0) & (lag <= 0) & (lag > -64) & (a >= 0) & (b >= 0)
        back = prior & (a == i)
        damage[q, b[back], 1] = True
        damage[q, a[prior & (b == i)], 0] = True
        hit[q, 7 - (-lag[back]) // 8, b[back]] = True
        fire = (kind == 2) & (g == 1) & (a >= 0) & (lag > 0)
        np.minimum.at(firstfire[q], a[fire], lag[fire])
        future = (kind == 1) & (g == 1) & (lag > 0) & (lag <= 128) & (a >= 0) & (b >= 0)
        legal = ((a == i) & (b // 5 == j // 5)) | ((b == i) & (a // 5 == j // 5))
        eligible = future & legal
        if not eligible.any():
            continue
        gap = lag[eligible].min()
        first = np.flatnonzero(eligible & (lag == gap))
        if len(first) > 1:
            tied[q] = True
            continue
        w = first.item()
        repeat = a[w] == i
        helper = b[w] if repeat else a[w]
        wait[q] = gap
        choice[q, helper, int(repeat)] = True
    slots = np.arange(10)
    alive = z["x"][:, -1, :, 5] > 0
    helpers = alive & (slots // 5 == victim[:, None] // 5)
    assert not (choice.any(2) & ~helpers).any()
    assert alive[np.arange(n), killer].all()
    use = firearm & helpers.any(1)
    print("sample, firearm, eligible, tied", n, firearm.sum(), use.sum(), tied[use].sum(), flush=True)
    result = dict(
        k=killer,
        v=victim,
        wait=wait,
        y=choice,
        live=alive,
        helpers=helpers,
        prior=damage,
        hit=hit,
        firstfire=firstfire,
        keys=keys,
        tie=tied,
    )
    return {k: u[use] for k, u in (z | v | result).items() if k != "lags"}


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / norm(x)[:, None].clip(min=1)


def dot(x, y):
    return (x * y).sum(1)


def yaw(x):
    a = np.deg2rad(x[:, 3])
    return np.column_stack([np.cos(a), np.sin(a)])


def align(x, y):
    ang, pitch = np.deg2rad(x[:, 3:5]).T
    axis = np.column_stack([np.cos(ang) * np.cos(pitch), np.sin(ang) * np.cos(pitch), -np.sin(pitch)])
    v = y[:, :3] - x[:, :3]
    v[:, 2] += 18 * (x[:, 11] - y[:, 11])
    return np.exp(55 * (dot(unit(v), axis).clip(-1, 1) - 1))


def probes(d, rows, helper, killer, victim, moves):
    """Static short horizontal traces using chest and head collision stops.
    No projected smoke or change to the shooter's position. A helper path
    is a line-of-sight test and need not be navigable.
    """
    from pathlib import Path

    from sight16 import TriangleMesh, clear, rtcore_scene

    n = len(rows)
    seen = np.zeros((n, len(moves), 8), bool)
    shifts = np.zeros((n, len(moves), 8, 3), dtype="f")
    sightline = np.zeros(n, bool)
    strides = np.stack(moves, axis=1) / 8
    strides *= np.minimum(1, 31.25 / np.linalg.norm(strides, axis=2, keepdims=True).clip(min=1))
    for name, ix in d.iloc[rows].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)

        def point(q, h=64, idx=ix):
            a = q[idx, :3].copy()
            a[:, 2] += h - (18 if h == 64 else 14) * q[idx, 11]
            return a

        eye, body = point(helper), point(helper, 45)
        sightline[ix] = clear(scene, eye, point(victim)) | clear(scene, eye, point(victim, 45))
        step = strides[ix]
        shift = np.zeros_like(step)
        walk = np.linalg.norm(step, axis=2) > 0
        enemy = np.broadcast_to(point(killer)[:, None], step.shape).reshape(-1, 3)
        chest = np.broadcast_to(point(killer, 45)[:, None], step.shape).reshape(-1, 3)
        for t in range(8):
            for pt in (eye, body):
                start = (pt[:, None] + shift)[walk]
                if len(start):
                    walk[walk] = clear(scene, start, start + step[walk])
            shift[walk] += step[walk]
            shots = (eye[:, None] + shift).reshape(-1, 3)
            targets = (body[:, None] + shift).reshape(-1, 3)
            view = clear(scene, shots, enemy) | clear(scene, shots, chest) | clear(scene, enemy, targets)
            seen[ix, :, t] = view.reshape(walk.shape)
            shifts[ix, :, t] = shift
        del mesh, scene, tri
    return sightline, seen, shifts


def features(z, d):
    g, j = np.where(z["helpers"])
    k = z["k"][g]
    v = z["v"][g]
    x = z["x"]
    now = x[:, -1]
    live = z["live"]
    cyc = rotate(live)
    other = cyc[g, j]
    a, b = now[g, j], now[g, k]
    anchor = x[g, -2, v]
    assert (anchor[:, 5] > 0).all()
    possible = z["possible"]
    wall = z["wall"][:, -1] & ~z["smoke"][:, -1]
    gap = norm(a[:, :3] - b[:, :3])
    victim = norm(a[:, :3] - anchor[:, :3])
    near = np.exp(-gap / 750)
    aim = align(a, b)
    back = align(b, a)
    count = z["helpers"].sum(1)
    state = np.column_stack(
        [
            j < 5,
            count[g],
            live[g].sum(1) - count[g],
            a[:, 13],
            a[:, 5],
            b[:, 5],
            a[:, 6],
            b[:, 6],
            a[:, 7],
            b[:, 7],
            a[:, 15],
            b[:, 15],
            a[:, 8].clip(0, 30),
            b[:, 8].clip(0, 30),
            a[:, 9],
            b[:, 9],
            a[:, 10],
            b[:, 10],
            near,
            np.exp(-victim / 450),
            aim,
            back,
            wall[g, j, k],
            wall[g, k, j],
            possible[g, -1, j, k],
            possible[g, -1, k, j],
            z["flash"][g, -1, j] > 0,
            z["flash"][g, -1, k] > 0,
            z["smoke"][g, -1, j, k],
            wall[g, j, k] * aim,
            wall[g, k, j] * back,
            aim * back,
        ]
    )
    # Each t in 0..7 stands for ages [56-8t,63-8t]. Sight is
    # estimated at its younger endpoint. Exclude 0..15 from cue matching.
    fire = z["fire"]
    shot = fire[g, :, k] > 0
    step = z["step"][g, :, k, j]
    sight = possible[g, 1:, j, k]
    hurt = z["hit"][g, :, j]
    bins = np.arange(8)
    cues = shot | step | sight | hurt
    at = np.max(np.where(cues & (bins >= 2) & (bins <= 5), bins, -1), axis=1)
    ok = at >= 0
    loc = np.arange(len(g)), at.clip(min=0)
    selected = np.column_stack([t[loc] & ok for t in [shot, step, sight, hurt]])
    history = np.column_stack(
        [
            z["prior"][g, j],
            fire[g, :, j].sum(1),
            fire[g, -2:, j].sum(1),
            shot.sum(1),
            step.sum(1),
            sight.sum(1),
            possible[g, :-1, k, j].sum(1),
            selected,
            ok,
            at,
        ]
    )
    # The last observed pose carries forward over occasional absent frames.
    pose = np.concatenate([x[:, :-2], x[:, -1:]], 1)
    last = np.maximum.accumulate(np.where(pose[:, :, :, 5] > 0, np.arange(33)[None, :, None], -1), 1)

    def sample(h, t):
        q = last[g, t, h]
        assert (q >= 0).all() and (q <= t).all()
        return pose[g, q, h]

    pre = 24 + at.clip(min=0)
    axis = unit(sample(k, pre)[:, :2] - sample(j, pre)[:, :2])

    def turns(actor, t):
        start = sample(actor, t)
        end = sample(actor, t + 3)
        before = sample(actor, t - 3)
        old = dot(yaw(start), axis)
        new = dot(yaw(end), axis)
        delta = (end[:, :2] - start[:, :2]) / 93.75
        close = dot(delta, axis).clip(-1, 1)
        side = abs(delta[:, 0] * axis[:, 1] - delta[:, 1] * axis[:, 0]).clip(max=1)
        brake = (norm(start[:, :2] - before[:, :2]) / 93.75 - norm(delta)).clip(-1, 1)
        focus = np.exp(20 * (new.clip(-1, 1) - 1)) - np.exp(20 * (old.clip(-1, 1) - 1))
        return ok[:, None] * np.column_stack([new - old, focus, close, side, brake, (new - old) * near, close * aim])

    actual = turns(j, pre)
    prior = turns(j, pre - 3)
    wrong = turns(other, pre)
    base = np.column_stack([state, history])
    forms = dict(
        state=state, history=base, turn=np.c_[base, actual], prior=np.c_[base, prior], wrong=np.c_[base, wrong]
    )
    # Does a competing enemy constrain a particular helper? Preserve all
    # other players, suppress only the killer/helper pair in this block.
    v0 = np.arange(10)
    u, w = np.where(live[g] & (v0 // 5 == k[:, None] // 5) & (v0 != k[:, None]))
    ally = g[u]
    helper = j[u]
    foe = now[ally, w]
    loc = now[ally, helper]
    threat = align(foe, loc)
    guard = align(loc, foe)
    direct = possible[ally, -1, w, helper]
    reverse = possible[ally, -1, helper, w]
    danger = unit(foe[:, :2] - loc[:, :2])
    span = 1 - dot(danger, unit(now[ally, k[u], :2] - loc[:, :2]))
    signal = np.column_stack(
        [
            np.exp(-norm(foe[:, :3] - loc[:, :3]) / 700),
            threat,
            guard,
            direct,
            reverse,
            threat * direct,
            guard * reverse,
            span * direct,
            possible[ally, :-1, w, helper].any(1),
            possible[ally, :-1, helper, w].any(1),
        ]
    )
    peak = np.zeros((len(g), signal.shape[1]))
    np.maximum.at(peak, u, signal)
    idgrid = np.full_like(live, -1, dtype=int)
    idgrid[g, j] = np.arange(len(g))
    idx = idgrid[g, other]
    assert (idx >= 0).all()
    forms["other"] = np.c_[base, peak]
    forms["swap"] = np.c_[base, peak[idx]]
    forms["combined"] = np.c_[base, peak, actual]

    # Clock-matched substitution using the latest possible 24-tick interval.
    forms["latest"] = np.c_[base, turns(j, np.full(len(j), 29))]

    # Can the helper reach a lane exposed to this killer? Fixed side
    # probes control for geometry. Dynamic probes change movement only.
    relative = b[:, :3] - a[:, :3]
    relative[:, 2] = 0
    axis2 = unit(relative)
    sideways = np.column_stack([-axis2[:, 1], axis2[:, 0], axis2[:, 2]])
    goal = anchor[:, :3] - a[:, :3]
    goal[:, 2] = 0
    front = unit(goal)

    def velocity(actor, when):
        diff = sample(actor, when)[:, :3] - sample(actor, when - 2)[:, :3]
        diff[:, 2] = 0
        return diff * 4

    current = velocity(j, 32)
    stale = velocity(j, 30)
    borrowed = velocity(other, 32)
    opens, seen, shifts = probes(
        d, z["r"][g], a, b, anchor, [200 * sideways, -200 * sideways, front * 200, current, -current, stale, borrowed]
    )
    fixed = seen[:, :3]
    left = fixed[:, :2].any((1, 2))
    body = fixed[:, 2].any(1)
    angle = dot(unit(a[:, :3] - b[:, :3]), unit(anchor[:, :3] - b[:, :3]))
    access = np.c_[
        state,
        opens,
        opens * np.exp(-victim / 450),
        angle,
        left,
        fixed[:, :2, :3].any((1, 2)),
        body,
        left * aim,
        body * aim,
        fixed.mean((1, 2)),
    ]
    forms["marker"] = np.c_[state, opens, opens * np.exp(-victim / 450), angle, body, body * aim, fixed[:, 2].mean(1)]
    forms["sideways"] = np.c_[state, left, fixed[:, :2, :3].any((1, 2)), left * aim, fixed[:, :2].mean((1, 2))]
    forms["access"] = access

    def moving(idx, v):
        lines = seen[:, idx]
        shifts1 = shifts[:, idx]
        dist = np.linalg.norm(shifts1 - goal[:, None], axis=2)
        close = (norm(goal) - dist.min(1)).clip(-200, 200) / 200
        impact = lines.any(1)
        return np.column_stack(
            [
                norm(v).clip(0, 250) / 250,
                dot(v, front).clip(-250, 250) / 250,
                close,
                close * opens,
                impact,
                lines[:, :3].any(1),
                impact * aim,
                impact * back,
                impact * close,
                lines.mean(1),
            ]
        )

    walk = moving(3, current)
    forms["velocity"] = np.c_[access, walk[:, :4]]
    forms["walk"] = np.c_[access, walk]
    forms["trigger"] = np.c_[access, walk, actual]
    forms["reverse"] = np.c_[access, moving(4, -current)]
    forms["lag"] = np.c_[access, moving(5, stale)]
    forms["peer"] = np.c_[access, moving(6, borrowed)]
    forms["events"] = np.c_[forms["walk"], history]
    forms["full"] = np.c_[forms["events"], actual]
    forms["placebo"] = np.c_[forms["events"], wrong]

    def flag(f):
        arr = np.zeros_like(live)
        arr[g, j] = f
        return arr

    return (
        g,
        j,
        forms,
        dict(
            active=flag(ok),
            open_lane=flag(seen[:, 3].any(1) & ~wall[g, j, k] & ~wall[g, k, j]),
            vacancy=flag((walk[:, 2] > 0.35) & opens & seen[:, 3].any(1)),
            gun=flag(selected[:, 0]),
            step=flag(selected[:, 1]),
            sight=flag(selected[:, 2]),
            hurt=flag(selected[:, 3]),
            other=flag(peak[:, 3] > 0),
            pin=flag(peak[:, 5] > 0.2),
            visible=flag(possible[g, -1, j, k]),
            away=flag(ok & (actual[:, 2] < -0.35)),
            toward=flag(ok & (actual[:, 2] > 0.35)),
        ),
    )


def race(x, y, group, a, b):
    """Multinomial over all surviving helpers times two directions and null."""
    train = a[group]
    test = b[group]
    scale = x[train].std(0).clip(min=0.1)
    mu = x[train].mean(0)
    design = np.column_stack([np.ones(len(x)), ((x - mu) / scale).clip(-5, 5)])
    X = design[train]
    index = (a.cumsum() - 1)[group[train]]
    first = np.r_[0, np.flatnonzero(np.diff(index)) + 1]
    assert len(first) == a.sum()
    Y = y[train].astype(float)
    observed = X.T @ Y
    # Design-only preconditioning. Zero intercept penalty.
    reg = np.full(X.shape[1], 35.0)
    reg[0] = 0
    change = np.linalg.inv(np.linalg.cholesky(X.T @ X / 12 + np.diag(reg))).T

    def objective(w):
        beta = change @ w.reshape(-1, 2)
        raw = X @ beta
        p = np.exp(raw)
        den = 1 + np.add.reduceat(p.sum(1), first)
        value = np.log(den).sum() - (observed * beta).sum() + 0.5 * (reg[:, None] * beta**2).sum()
        grad = X.T @ (p / den[index, None]) - observed + reg[:, None] * beta
        return value, (change.T @ grad).ravel()

    init = np.zeros_like(observed)
    init[0] = np.log((Y.sum(0) + 1) / len(X))
    fit = minimize(
        objective,
        np.linalg.solve(change, init).ravel(),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-9, maxiter=120),
    )
    assert fit.success and abs(fit.jac).max() < 0.01, fit.message
    logits = design[test] @ (change @ fit.x.reshape(-1, 2))
    p = np.exp(logits)
    row = (b.cumsum() - 1)[group[test]]
    return p / (1 + np.bincount(row, p.sum(1)))[row, None]


def predict(d, z, g, j, forms):
    r = z["r"]
    folds = list(partners(d, r, 0, "both", True))
    np.testing.assert_array_equal(sum(b.astype(int) for a, b in folds), np.ones(len(r)))
    y = z["y"][g, j]
    result = {}
    for name, x in forms.items():
        pred = np.zeros_like(z["y"], dtype=float)
        for a, b in folds:
            test = b[g]
            pred[g[test], j[test]] = race(x, y, g, a, b)
        assert (pred.sum((1, 2)) < 1).all()
        result[name] = pred
        print(name, scores(pred, z["y"])["joint"].mean(), flush=True)
    return result


def scores(p, y):
    delta = p - y
    none = delta.sum((1, 2)) ** 2
    sides = delta.sum(1)
    return dict(
        joint=(delta**2).sum((1, 2)) + none,
        side=(sides**2).sum(1) + none,
        trade=sides[:, 0] ** 2,
        repeat=sides[:, 1] ** 2,
        balance=(sides[:, 0] - sides[:, 1]) ** 2,
    )


def evaluate(d, z, m, pred, rows):
    r = z["r"]
    n = len(r)
    y = z["y"]
    ncore = len(load_forecasts()[0])
    opening = z["live"].sum(1) == 9
    h = z["helpers"]
    data = {k: scores(v, y) for k, v in pred.items()}
    first = np.zeros(n, bool)
    order = np.lexsort((z["tick"], z["keys"]))
    first[order[np.unique(z["keys"][order], return_index=True)[1]]] = True
    scopes = dict(
        all=r >= 0,
        core=r < ncore,
        extra=r >= ncore,
        opening=opening,
        later=~opening,
        first=first,
        multiple=h.sum(1) > 1,
        unseen=~m["visible"].any(1),
        no_prior=~(z["prior"].any(2) & h).any(1),
        gun=m["gun"].any(1),
        step=m["step"].any(1) & z["available"],
        open_lane=m["open_lane"].any(1),
        vacancy=m["vacancy"].any(1),
    )
    main = [
        ("walk", "state"),
        ("access", "state"),
        ("walk", "access"),
        ("walk", "peer"),
        ("walk", "lag"),
        ("trigger", "walk"),
        ("turn", "history"),
        ("turn", "wrong"),
    ]
    tests = [
        ("history", "state"),
        ("turn", "prior"),
        ("turn", "latest"),
        ("other", "history"),
        ("other", "swap"),
        ("combined", "other"),
        ("access", "marker"),
        ("access", "sideways"),
        ("marker", "state"),
        ("sideways", "state"),
        ("walk", "reverse"),
        ("walk", "velocity"),
        ("events", "walk"),
        ("full", "events"),
        ("full", "placebo"),
    ]
    for scope, use in scopes.items():
        stats = bootstrap(d, r[use])
        for key, ref in main + (tests if scope == "all" else []):
            for target in data[key] if scope == "all" else ["joint"]:
                a = data[key][target][use]
                b = data[ref][target][use]
                rows.append(
                    dict(
                        scope=scope,
                        task=target,
                        model=key,
                        ref=ref,
                        n=use.sum(),
                        trade=y[use, :, 0].sum(),
                        repeat=y[use, :, 1].sum(),
                        score=a.mean(),
                        base=b.mean(),
                        **stats(b - a),
                    )
                )


def calls(d, z, m, pred, rows):
    r = z["r"]
    y = z["y"]
    for name in ["state", "access", "walk", "trigger"]:
        p = pred[name]
        for role, task in enumerate(["trade_call", "repeat_call"]):
            top = p[:, :, role].argmax(1)
            ix = np.arange(len(r))
            confidence = p[ix, top, role]
            correct = y[ix, top, role]
            for cut in [0.2, 0.4]:
                use = confidence >= cut
                if use.sum() < 15:
                    continue
                hit = use & correct
                stats = bootstrap(d, r[use])
                rows.append(
                    dict(
                        scope="all",
                        task=task,
                        model=name,
                        cut=cut,
                        n=use.sum(),
                        score=correct[use].mean(),
                        base=confidence[use].mean(),
                        **stats(correct[use] - confidence[use]),
                        hits=hit.sum(),
                        false=(use & ~correct).sum(),
                        half=(hit & (z["wait"] >= 32)).sum(),
                        one=(hit & (z["wait"] >= 64)).sum(),
                        wrong_role=(use & y[ix, top, 1 - role]).sum(),
                        none=(use & ~y.any((1, 2))).sum(),
                        total=y[:, :, role].sum(),
                        quiet=(hit & (z["firstfire"][ix, top] >= 32) & (z["wait"] >= 32)).sum() if role == 0 else None,
                    )
                )
    # Candidate-specific descriptive rates. Several helpers can share an
    # event, so intervals below resample series rather than helper rows.
    g, j = np.where(z["helpers"])
    actual = y[g, j]
    for key, flag in m.items():
        use = flag[g, j]
        if key == "step":
            use &= z["available"][g]
        if use.sum() < 30:
            continue
        stats = bootstrap(d, r[g[use]])
        for name in ["state", "walk"]:
            for role, task in enumerate(["trade_helper", "repeat_helper"]):
                target = actual[use, role]
                p = pred[name][g[use], j[use], role]
                rows.append(
                    dict(
                        scope=key,
                        task=task,
                        model=name,
                        n=use.sum(),
                        hits=target.sum(),
                        score=target.mean(),
                        base=p.mean(),
                        **stats(target - p),
                    )
                )


def main():
    d = development()[0]
    z = load(d)
    g, j, forms, m = features(z, d)
    p = predict(d, z, g, j, forms)
    rows = []
    evaluate(d, z, m, p, rows)
    calls(d, z, m, p, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "replyturn.csv", index=False, float_format="%.9g")
    print(table.query("scope=='all' and task=='joint'").iloc[:, :13].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
