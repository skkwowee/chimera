"""Projected routes to a firing angle at regular preplant pauses.

One opposing pair is nominated per pause, maximizing 2 times current
potential sight in either direction plus a projected line indicator
(islegrid front) plus exp(-range/900) times (0.25 + summed exp(-angle/20)).
The same pair enters every model, including missed contacts and rounds
ending early. Labels are first positive opposing gun damage WITHIN that
pair at ticks 1..31, 32..63, 64..192, or absent. Another engagement can
come first. First counts correct calls where no other pair hit earlier,
including same-tick ties. No contact or participant is selected by future
labels. Inputs are observer telemetry, not inferred choices or hearing.

Straight includes radial closing, position, equipment, readiness, aim,
sight and linear projection, steps, weapon discharge and injury history.
Undirected and raw add old center-snap path lengths and clipped changes
with undirected and directed travel respectively. Static adds smoothed
distance, detour and heading alignment to the third successor. Full also
adds motion along prior route directions, one and half second progress.
Lag shifts this motion one second back. Wrong rotates just the motion
block among living players on each team. Hidden closing and opening
refer to >0.5 and <-0.5 summed normalized approaches along prior route
headings with no static sight in either direction.

Cache x and lag use islegrid ordering. Blend lengths from up to four
snaps per endpoint with Gaussian weights (scale 85), range below 180,
z mismatch at most 80 and static clearance 40 units above ground.
Fallback is straight. Use nearest qualifying snaps to follow directed
shortest paths between centers. Corner considers that starting node
and four successors within 850 total travel units. Probe clearance from
60 above the node to 45 above the stationary opponent. The first clear
distance W includes distance to initial node. W is infinite on failure.
This proxy ignores moving obstructions, smoke, player size, reaction
time and the feasibility of a jump. Near and distant openings require
static blockage and max exp(-W/290) above .50 or below .20. Bare uses
opening geometry and heading. Corner adds opening time discounted by
half-second displacement along bearing to the clear node. Backward
reverses that displacement. Mismatch rotates both endpoints within
the living teams for this entire opening block.

Strict folds exclude series, both teams, tournament and map. Ridge
softmax pooled by clock. Paired series intervals at fixed forecasts
are pointwise, excluding model and threshold search. Joint Brier sums
over all four outcomes. Positive gain favors the second named model.
First chronological alert per round for each threshold, no requirement
to survive. Delayed alerts count early pair contact as a miss. 64 Hz.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE, I, J
from leanwarn16 import first
from pairpaths16 import graph
from scipy.optimize import minimize
from scipy.sparse.csgraph import dijkstra
from shoalgap16 import estimates
from sight16 import TriangleMesh, clear, rtcore_scene

SAVE = OUT / "tarnroute-local.npz"
REV = J * 5 + I % 5


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1)


def corner(scene, pose, node, pred, tree, available):
    """Potential first open center. Target stays put, no future telemetry."""
    src = node[:, I]
    dst = node[:, J]
    ok = available[:, I] & available[:, J]
    p = pose[:, -1, I, :3]
    goal = pose[:, -1, J, :3]
    motion = (p - pose[:, -2, I, :3]) / 125
    prev = (pose[:, -2, I, :3] - pose[:, -3, I, :3]) / 125
    yaw = np.deg2rad(pose[:, -1, I, 3])
    facing = np.stack([np.cos(yaw), np.sin(yaw)], 2)
    wait = np.full(src.shape, np.inf)
    head = np.zeros_like(p)
    length = np.zeros(src.shape)
    last = p
    for _ in range(5):
        way = tree.data[src]
        length += np.linalg.norm(way - last, axis=2)
        use = ok & np.isinf(wait) & (length < 850)
        u, v = np.where(use)
        if len(u):
            openray = clear(scene, way[u, v] + [0, 0, 60], goal[u, v] + [0, 0, 45])
            i, j = u[openray], v[openray]
            wait[i, j] = length[i, j]
            head[i, j] = way[i, j] - p[i, j]
        last = way
        nxt = pred[dst, src]
        ok &= nxt >= 0
        src = np.where(ok, nxt, src)
    direction = unit(head[:, :, :2])
    speed = (motion[:, :, :2] * direction).sum(2)
    stale = (prev[:, :, :2] * direction).sum(2)
    face = (facing * direction).sum(2)
    near = np.exp(-wait / 290)
    return np.stack(
        [
            near,
            near**2,
            near * speed,
            near * face,
            near * stale,
            np.isfinite(wait),
            np.exp(-np.maximum(wait - speed * 125, 0) / 180),
            np.exp(-np.maximum(wait + speed * 125, 0) / 180),
        ],
        axis=2,
    )


def world(name, pose):
    root = Path.home() / ".awpy"
    tree, graph0 = graph(root / "navs" / f"de_{name}.json")
    paths, pred = dijkstra(graph0.T, return_predecessors=True)
    tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
    scene = rtcore_scene.EmbreeScene()
    mesh = TriangleMesh(scene, tri)
    xyz = pose[..., :3].reshape(-1, 3)
    gap, node = tree.query(xyz, k=4)
    points = tree.data[node]
    high = np.abs(xyz[:, None, 2] - points[:, :, 2]) > 80
    ray = clear(scene, np.repeat(xyz, 4, axis=0) + [0, 0, 40], points.reshape(-1, 3) + [0, 0, 40]).reshape(-1, 4)
    ok = ray & ~high & (gap < 180)
    wt = (np.exp(-((gap / 85) ** 2)) * ok).reshape(-1, 10, 4)
    node = node.reshape(-1, 10, 4)
    best = node[np.arange(len(node))[:, None], np.arange(10), wt.argmax(2)]
    probe = corner(scene, pose, best[4::5], pred, tree, wt[4::5].sum(2) > 0)
    del scene, mesh, tri
    pos = xyz.reshape(-1, 10, 3)
    line = pos[:, J] - pos[:, I]
    direct = np.linalg.norm(line, axis=2)
    tot = np.zeros_like(direct)
    mass = np.zeros_like(direct)
    for i in range(4):
        for j in range(4):
            dist = paths[node[:, J, j], node[:, I, i]]
            w = wt[:, I, i] * wt[:, J, j] * np.isfinite(dist)
            mass += w
            tot += np.maximum(np.where(w > 0, dist, 0), direct) * w
    length = np.where(mass > 0, tot / mass.clip(min=1e-9), direct)
    src, dst = best[:, I], best[:, J]
    dev = src
    for _ in range(3):
        p = pred[dst, dev]
        dev = np.where(p >= 0, p, dev)
    dif = tree.data[dev] - pos[:, I]
    direction = np.where(((dev == dst) | (mass == 0) | (dev == src))[:, :, None], line, dif)
    head = unit(direction[:, :, :2])
    yaw = np.deg2rad(pose.reshape(-1, 10, pose.shape[-1])[:, I, 3])
    aim = np.stack([np.cos(yaw), np.sin(yaw)], axis=2)
    face = (head * aim).sum(2)
    align = (head * unit(line[:, :, :2])).sum(2)
    n = len(pose)
    turn = head.reshape(n, 5, 50, 2)
    walk = pose[:, :, I, :2]
    run = np.diff(walk, axis=1)
    toward = (run * turn[:, :-1]).sum(3) / 125
    D = length.reshape(n, 5, 50)
    travel = np.linalg.norm(run, axis=3)
    lim = travel + travel[:, :, REV] + 20
    close = (-np.diff(D, axis=1)).clip(-lim, lim) / 125

    def collect(k):
        t = k + 1
        near = np.exp(-D[:, t] / 700)
        rate = toward[:, k]
        step = rate + toward[:, k, REV]
        progress = (close[:, k] + close[:, k - 1]) / 2
        drift = (D[:, t] - direct.reshape(n, 5, 50)[:, t]) / 1200
        angle = face.reshape(n, 5, 50)[:, t]
        return np.stack(
            [
                near,
                drift,
                align.reshape(n, 5, 50)[:, t],
                angle,
                rate,
                step,
                progress,
                close[:, k],
                near * rate,
                near * step,
                angle * near,
                near * progress,
            ],
            2,
        )

    return collect(3), collect(1), probe


def prepare():
    d, h = development()[:2]
    with np.load(FILE) as f:
        r, valid = f["r"], f["valid"]
    x = np.zeros((*valid.shape, 12), "f")
    lag = x.copy()
    rays = np.zeros((*valid.shape, 8), "f")
    for name, idx in d.iloc[r].groupby("map").indices.items():
        print(name, len(idx), flush=True)
        x[idx], lag[idx], rays[idx] = world(name, h[r[idx], -5:, :, :4])
    assert np.isfinite(x).all() and np.isfinite(lag).all()
    if SAVE.exists():
        with np.load(SAVE) as f:
            np.testing.assert_array_equal(f["r"], r)
            np.testing.assert_array_equal(f["x"], x * valid[:, :, None])
            np.testing.assert_array_equal(f["lag"], lag * valid[:, :, None])
    else:
        np.savez(SAVE, r=r, valid=valid, x=x * valid[:, :, None], lag=lag * valid[:, :, None])
    file = OUT / "tarnroute-rays-local.npz"
    if file.exists():
        with np.load(file) as f:
            np.testing.assert_array_equal(f["r"], r)
            np.testing.assert_array_equal(f["probe"], rays * valid[:, :, None])
    else:
        np.savez(file, r=r, valid=valid, probe=rays * valid[:, :, None])


def design():
    d, h = development()[:2]
    with np.load(SAVE) as f:
        r = f["r"]
        valid = f["valid"]
        now = f["x"]
        lag = f["lag"]
    frame = d.iloc[r].reset_index(drop=True)
    ix = np.arange(len(r))
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_array_equal(valid, f["valid"])
        st = f["base"][:, :25]
        pr = f["front"][:, :25]
        view = np.maximum(st[:, :, 9], st[:, :, 10])
        rank = 2 * view + pr[:, :, :4].max(2) + st[:, :, 0] * (0.25 + st[:, :, 2] + st[:, :, 3])
        k = rank.argmax(1)
        assert valid[ix, k].all()
        back = REV[k]
        s = st[ix, k]
        c = f["cue"][ix, k]
        front = pr[ix, k]
        tr, te = f["strict_train"], f["strict_test"]
    with np.load(OUT / "reticleevent-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        hit = f["hurt"]
    firsthit = np.minimum(hit[ix, k], hit[ix, back])
    times = np.searchsorted([31, 63, 192], firsthit)
    assert not (firsthit <= 0).any()
    same = (firsthit == hit.min(1)) & (firsthit <= 192)
    t, j = I[k], J[k]
    pose = h[r, -3:, :, :6]
    actor = pose[ix, :, t, :3]
    other = pose[ix, :, j, :3]
    line = other - actor
    direct = np.linalg.norm(line, axis=2)
    near = s[:, 0]
    np.testing.assert_allclose(np.exp(-direct[:, -1] / 900), near, atol=0.00001)
    a = np.diff(actor, axis=1)
    b = np.diff(other, axis=1)
    toward = (a * unit(line[:, :-1])).sum(2) / 125
    backstep = -(b * unit(line[:, :-1])).sum(2) / 125
    approach = toward + backstep
    close = (direct[:, 0] - direct[:, -1]) / 250
    height = abs(line[:, -1, 2]) / 250
    team = pose[:, -1, :, 5] > 0
    peer = rotate(team)
    mismatch = 5 * peer[ix, t] + peer[ix, j] % 5
    assert valid[ix, mismatch].all()
    linebase = np.c_[
        near,
        near**2,
        direct[:, -1] / 2500,
        height,
        s[:, 2] + s[:, 3],
        s[:, 4],
        s[:, 5] + s[:, 6],
        s[:, 7] + s[:, 8],
        s[:, 9] + s[:, 10],
        s[:, 11] + s[:, 12],
        s[:, 13] + s[:, 14],
        s[:, 15],
        s[:, 16] + s[:, 17],
        s[:, 18] + s[:, 19],
        s[:, 20] + s[:, 21],
        s[:, 22] + s[:, 23],
        s[:, 24] + s[:, 25],
        s[:, 27] + s[:, 29],
        front[:, :4].sum(1),
        front[:, 4:6].sum(1),
        c[:, :2].sum(1),
        c[:, 4:6].sum(1),
        c[:, 6:8].sum(1),
        c[:, 8:10].sum(1),
        team.sum(1) / 10,
        close,
        approach[:, 1],
        approach[:, 0],
        np.minimum(toward[:, 1], backstep[:, 1]),
        near * close,
        close * (s[:, 2] + s[:, 3]),
    ]
    old = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[r]
    raw = old[ix, :, t, j, 3]
    inv = old[ix, :, j, t, 3]
    travel = np.linalg.norm(actor[:, 2] - actor[:, 0], axis=1) + np.linalg.norm(other[:, 2] - other[:, 0], axis=1) + 35

    def rawdir(g):
        dist = g[:, 1]
        speed = (g[:, 0] - dist).clip(-travel, travel) / 250
        near0 = np.exp(-dist / 700)
        return np.c_[near0, (dist - direct[:, 2]) / 1200, speed, speed * near0]

    baseline = np.c_[linebase, rawdir(raw) + rawdir(inv), np.abs(rawdir(raw) - rawdir(inv))[:, 0]]

    def nav(values, key):
        e, op = values[ix, key], values[ix, REV[key]]
        both = (e + op) * 0.5
        return np.c_[
            both[:, [0, 1, 2, 3, 10]],
            np.minimum(e[:, 3], op[:, 3]),
            both[:, [5, 6, 7, 9, 11]],
            np.minimum(e[:, 4], op[:, 4]),
        ]

    ext = nav(now, k)
    ctrl = nav(now, mismatch)
    older = nav(lag, k)
    static = np.c_[baseline, ext[:, :6]]
    X = dict(
        undirected=np.c_[linebase, 2 * rawdir(old[ix, :, t, j, 1])],
        straight=linebase,
        raw=baseline,
        static=static,
        full=np.c_[static, ext[:, 6:]],
        lag=np.c_[static, older[:, 6:]],
        wrong=np.c_[static, ctrl[:, 6:]],
    )
    with np.load(OUT / "tarnroute-rays-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        probe = f["probe"]

    def rays(key, rev=False):
        a, b = probe[ix, key], probe[ix, REV[key]]
        tag = 7 if rev else 6
        return np.c_[
            a[:, 0] + b[:, 0],
            np.maximum(a[:, 0], b[:, 0]),
            a[:, 1] + b[:, 1],
            a[:, 3] + b[:, 3],
            a[:, 5] + b[:, 5],
            a[:, tag] + b[:, tag],
            np.maximum(a[:, tag], b[:, tag]),
            (a[:, 0] + b[:, 0]) * (s[:, 2] + s[:, 3]),
        ]

    X["bare"] = np.c_[X["full"], rays(k)[:, [0, 1, 2, 3, 4, 7]]]
    X["corner"] = np.c_[X["full"], rays(k)]
    X["backward"] = np.c_[X["full"], rays(k, True)]
    X["mismatch"] = np.c_[X["full"], rays(mismatch)]
    blocked = (s[:, 13] + s[:, 14]) == 0
    quiet = c[:, :2].sum(1) == 0
    masks = dict(
        all=r >= 0,
        blocked=blocked,
        quiet_blocked=blocked & quiet,
        nuke=frame["map"].to_numpy() == "nuke",
        hidden_closing=blocked & (ext[:, 6] > 0.5),
        hidden_opening=blocked & (ext[:, 6] < -0.5),
    )
    masks.update(near_opening=blocked & (rays(k)[:, 1] > 0.50), distant_opening=blocked & (rays(k)[:, 1] < 0.20))
    return frame, tr, te, X, times, masks, firsthit, same


def train(x, y, test):
    mean = x.mean(0)
    scale = x.std(0).clip(0.08)
    a = np.c_[np.ones(len(x)), ((x - mean) / scale).clip(-5, 5)]
    b = np.c_[np.ones(len(test)), ((test - mean) / scale).clip(-5, 5)]
    prior = np.log((y.sum(0) + 0.5) / (len(y) + 2))
    reg = np.eye(a.shape[1]) * 120
    reg[0, 0] = 0
    pre = np.linalg.inv(np.linalg.cholesky(0.10 * (a.T @ a) + reg)).T
    penalty = pre.T @ reg @ pre
    z = a @ pre
    target = z.T @ y

    def objective(u):
        w = u.reshape(-1, 4)
        logits = z @ w + prior
        v = np.exp(logits)
        den = v.sum(1)
        loss = np.log(den).sum() - np.sum(w * target) + 0.5 * np.sum(w * (penalty @ w))
        grad = z.T @ (v / den[:, None]) - target + penalty @ w
        return loss, grad.ravel()

    res = minimize(
        objective, np.zeros(z.shape[1] * 4), jac=True, method="L-BFGS-B", options={"ftol": 1e-8, "maxiter": 70}
    )
    assert res.success
    p = np.exp((b @ pre) @ res.x.reshape(-1, 4) + prior)
    return p / p.sum(1)[:, None]


def predict(X, y, tr, te):
    result = {k: np.zeros_like(y) for k in X}
    assert (te.sum(0) == 1).all()
    for n, (a, b) in enumerate(zip(tr, te, strict=True)):
        for name, x in X.items():
            result[name][b] = train(x[a], y[a], x[b])
        if n % 10 == 0:
            print("fit", n, flush=True)
    return result


def score(frame, tr, te, X, times, masks, firsthit, same):
    y = np.eye(4)[times]
    z = predict(X, y, tr, te)
    table = []
    contrasts = [
        ("undirected", "raw"),
        ("full", "bare"),
        ("bare", "corner"),
        ("straight", "raw"),
        ("raw", "static"),
        ("static", "full"),
        ("lag", "full"),
        ("wrong", "full"),
        ("raw", "full"),
        ("full", "corner"),
        ("straight", "corner"),
        ("backward", "corner"),
        ("mismatch", "corner"),
    ]
    for group, mask in masks.items():
        for name, a in dict(joint=None, instant=[0], delayed=[2], any=[0, 1, 2]).items():
            if group not in ("all", "blocked") and name not in ("joint", "any"):
                continue

            def target(x, mask=mask, a=a):
                return x[mask] if a is None else x[mask][:, a].sum(1, keepdims=True)

            goal = target(y)
            loss = {k: np.square(target(p) - goal).sum(1) for k, p in z.items()}
            delta = np.column_stack([loss[b] - loss[m] for b, m in contrasts])
            ci, n, wins = estimates(frame.loc[mask], delta)
            for j, (b, m) in enumerate(contrasts):
                table.append(
                    dict(
                        section="scores",
                        scope=group,
                        target=name,
                        base=b,
                        model=m,
                        n=mask.sum(),
                        series=n,
                        rate=goal.mean() if a else None,
                        mean=target(z[m]).mean() if a else None,
                        start=loss[b].mean(),
                        brier=loss[m].mean(),
                        gain=delta[:, j].mean(),
                        low=ci[0, j],
                        high=ci[1, j],
                        up=wins[j],
                    )
                )
    seq = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    for key in ("straight", "raw", "full", "corner", "mismatch"):
        p = z[key]
        for label, prob, valid, hit, cuts in [
            ("any", 1 - p[:, 3], masks["all"], times < 3, [0.25, 0.5]),
            ("blocked", 1 - p[:, 3], masks["blocked"], times < 3, [0.2, 0.35]),
            ("delayed", p[:, 2], masks["blocked"], times == 2, [0.12, 0.20]),
        ]:
            for cut in cuts:
                ids = first(valid & (prob >= cut), seq, frame.seconds.to_numpy())
                if len(ids) < 10:
                    continue
                ok = ids[hit[ids]]
                interval, n, _ = estimates(frame.iloc[ids], hit[ids, None].astype(float))
                table.append(
                    dict(
                        section="calls",
                        target=label,
                        model=key,
                        threshold=cut,
                        n=len(ids),
                        series=n,
                        hits=len(ok),
                        mean=prob[ids].mean(),
                        rate=hit[ids].mean(),
                        low=interval[0, 0],
                        high=interval[1, 0],
                        lead32=(firsthit[ok] >= 32).sum(),
                        lead64=(firsthit[ok] >= 64).sum(),
                        first=same[ok].sum(),
                        median=np.median(firsthit[ok]) if len(ok) else None,
                    )
                )
    out = pd.DataFrame(table)
    out.to_csv(OUT / "tarnroute.csv", index=False, float_format="%.9f")
    print(
        out.loc[
            (out.scope == "all") & (out.target == "joint"),
            ["base", "model", "start", "brier", "gain", "low", "high", "up"],
        ]
        .round(6)
        .to_string(index=False)
    )
    print(
        out.loc[
            (out.section == "calls") & out.model.eq("corner"),
            ["target", "threshold", "n", "hits", "rate", "mean", "first", "lead32", "lead64"],
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    prepare()
    score(*design())
