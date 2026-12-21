"""Can the route a player faces reveal a new incoming line of fire?

Spectator development study. At each regular preplant cutoff take all
living players with an opponent within 1000 units and no four-point
static line to or from any living opponent. Compare paths up to 125,
250 and 500 distance units toward both static sites with continued or
45-degree altered motion over 0.5, 1 and 2 seconds. The personal route
uses observed heading and motion with a small team-site prior. Freeze opponents, crouch offsets,
readiness, impairment and smoke. No future position is consulted.

Predict a recipient of the next opposing firearm damage within 192 ticks.
Tied recipients count, and any absent or early end with no such damage
is negative. This is potential exposure, not a visibility or perception
claim. Mesh centers, smoke ellipsoids and extrapolations are approximate.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from exactbridge16 import partners
from firstrike16 import I, J
from gapradar16 import sites
from history16 import DEST, OUT, development, load_forecasts
from pairpaths16 import graph
from risknav16 import centers
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene

ROOT = Path.home() / ".awpy"
CACHE = OUT / "edgepath-local.npz"


def eligible(h):
    x = h[:, -1]
    live = x[..., 5] > 0
    pre = ~x[:, :, 13].any(1)
    wall = np.load(OUT / "sight-local.npy", mmap_mode="r")[:, -1].any(3)
    side = np.arange(10) // 5
    enemy = live[:, None, :] & live[:, :, None] & (side[None] != side[:, None])
    visible = (enemy & (wall | wall.swapaxes(1, 2))).any(2)
    gap = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    near = np.where(enemy, gap, np.inf).min(2)
    return np.where(live & pre[:, None] & ~visible & (near <= 1000))


def site_paths(name, x, nav, settings):
    tree, adj = graph(ROOT / "navs" / f"de_{name}.json")
    dist, node = tree.query(x)
    out = np.broadcast_to(x[:, None, None], (len(x), 2, 3, 3)).copy()
    for s, root in enumerate(sites(name, tree.data, settings)):
        cost, nxt, _ = dijkstra(adj.T, indices=root, min_only=True, return_predecessors=True)
        valid = np.isfinite(cost[node]) & (dist < 180)
        np.testing.assert_array_equal(valid, nav[:, s])
        use = np.flatnonzero(valid)
        walked = dist[use].copy()
        where = node[use].copy()
        for k, limit in enumerate([125, 250, 500]):
            for _ in range(len(tree.data)):
                go = nxt[where]
                step = cost[where] - cost[go.clip(min=0)]
                ok = (go >= 0) & (walked + step <= limit)
                if not ok.any():
                    break
                walked[ok] += step[ok]
                where[ok] = go[ok]
            else:
                raise ValueError("cycle in graph")
            moved = where != node[use]
            out[use[moved], s, k] = tree.data[where[moved]]
            assert (np.linalg.norm(out[:, s, k] - x, axis=1) <= limit + 0.01).all()
    return out


def extrapolate(scene, h, r, v):
    pos = h[r, -1, v]
    eye = pos[:, :3].copy()
    torso = eye.copy()
    eye[:, 2] += 64 - 18 * pos[:, 11]
    torso[:, 2] += 45 - 14 * pos[:, 11]
    step = pos[:, :3] - h[r, -2, v, :3]
    step[:, 2] = 0
    step *= np.minimum(1, 125 / np.linalg.norm(step, axis=1).clip(min=1))[:, None]
    perp = step[:, [1, 0, 2]].copy()
    perp[:, 0] *= -1
    speed = np.stack([step, (step + perp) * 0.70710678, (step - perp) * 0.70710678], axis=1)
    shift = np.zeros_like(speed)
    live = np.linalg.norm(speed, axis=2) > 0
    out = []
    for t in range(4):
        target = shift + speed
        for origin in [eye, torso]:
            if live.any():
                live[live] = clear(scene, (origin[:, None] + shift)[live], (origin[:, None] + target)[live])
        shift[live] = target[live]
        if t != 2:
            out.append(shift.copy())
    return np.stack(out, axis=2)


def smoke_test(eye, torso, active):
    # Same ellipsoid around each contemporaneous center as smokerays16.
    hit = np.zeros(torso.shape[:2], bool)
    for k in range(active.shape[1]):
        use = np.isfinite(active[:, k, 0])
        if not use.any():
            continue
        scale = np.array([144, 144, 100])
        origin = eye[use]
        ray = (torso[use] - origin[:, None]) / scale
        offset = (active[use, k] + [0, 0, 60] - origin) / scale
        t = ((ray * offset[:, None]).sum(2) / (ray * ray).sum(2).clip(min=1e-12)).clip(0, 1)
        hit[use] |= ((offset[:, None] - ray * t[..., None]) ** 2).sum(2) <= 1
    return hit


def aim(eye, body, pose, scope):
    yaw, pitch = np.deg2rad(pose[:, 3:5]).T
    c, s = np.cos(yaw), np.sin(yaw)
    facing = np.stack([c * np.cos(pitch), s * np.cos(pitch), -np.sin(pitch)], 1)
    across = np.stack([-s, c, np.zeros_like(s)], 1)
    up = np.cross(facing, across)
    delta = body - eye[:, None]
    distance = np.linalg.norm(delta, axis=2).clip(min=1)
    forward = (delta * facing[:, None]).sum(2)
    width = abs((delta * across[:, None]).sum(2))
    high = abs((delta * up[:, None]).sum(2))
    view = (width < forward * np.where(scope[:, None], 0.45, 4 / 3)) & (
        high < forward * np.where(scope[:, None], 0.3, 0.75)
    )
    angle = np.degrees(np.arccos(np.clip(forward / distance, -1, 1)))
    return np.exp(-angle / 16) * view, view & (angle < 15), np.exp(-distance / 1100)


def extract(d, h, r, v):
    x = h[:, -1]
    live = x[..., 5] > 0
    clip = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1]
    ready = (clip[..., 0] >= 4) & (clip[..., 1] > 0) & (clip[..., 2] == 0)
    flash = np.load(OUT / "flashleft-local.npy", mmap_mode="r")[:, -1] > 0
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -1, :, 2] > 0
    clouds = centers(d, x)
    active = np.full((len(d), max(map(len, clouds)), 3), np.nan)
    for k, l in enumerate(clouds):
        if l:
            active[k, : len(l)] = l
    meta = json.loads((ROOT / "maps/map-data.json").read_text())
    nav = np.load(OUT / "pressgrid-local.npz")["nav"][r, :, -1, v]
    # Validate frozen-opponent extrapolations against pathgrid's independent rays.
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    index = np.full((10, 10), -1)
    index[I, J] = np.arange(len(I))
    # Six metrics per candidate: wall, smoke-cleared distance, live and stale
    # aim risk, 15-degree ready gate, and smoke-ignorant live risk.
    metric = np.zeros((len(r), 5, 3, 6), np.float32)
    shooter = np.full((len(r), 5, 3), -1, np.int8)
    travel = np.empty((len(r), 2, 3, 3), np.float32)
    checked = 0
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(ROOT / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        travel[ix] = site_paths(name, x[r[ix], v[ix], :3], nav[ix], meta["de_" + name])
        for start in range(0, len(ix), 2048):
            ids = ix[start : start + 2048]
            rows = r[ids]
            who = v[ids]
            shift = extrapolate(scene, h, rows, who)
            pos = x[rows, who]
            torso = pos[:, :3].copy()
            head = torso.copy()
            torso[:, 2] += 45 - 14 * pos[:, 11]
            head[:, 2] += 64 - 18 * pos[:, 11]
            body = travel[ids].copy()
            body[..., 2] += 45 - 14 * pos[:, None, None, 11]
            high = travel[ids].copy()
            high[..., 2] += 64 - 18 * pos[:, None, None, 11]
            torso = np.concatenate([body, torso[:, None, None] + shift], axis=1).reshape(-1, 15, 3)
            head = np.concatenate([high, head[:, None, None] + shift], axis=1).reshape(-1, 15, 3)
            foes = (1 - who[:, None] // 5) * 5 + np.arange(5)
            u, k = np.where(live[rows[:, None], foes])
            s = foes[u, k]
            a = rows[u]
            eye = x[a, s, :3].copy()
            eye[:, 2] += 64 - 18 * x[a, s, 11]
            rays = np.repeat(eye, 15, axis=0)
            wall = clear(scene, rays, torso[u].reshape(-1, 3)).reshape(-1, 15)
            pair = index[s, who[u]]
            np.testing.assert_array_equal(
                wall[:, 6:].reshape(-1, 3, 3)[:, :, :2], grid[a, pair, 0, :2, 0, 1:].transpose(0, 2, 1)
            )
            checked += len(u) * 6
            wall |= clear(scene, rays, head[u].reshape(-1, 3)).reshape(-1, 15)
            see = wall & ~smoke_test(eye, torso[u], active[a])
            current, gate, near = aim(eye, torso[u], x[a, s], scope[a, s])
            old = aim(eye, torso[u], h[a, -3, s], scope[a, s])[0]
            gun = ready[a, s, None] & ~flash[a, s, None]
            arm = (0.3 + 0.7 * ready[a, s, None]) * ~flash[a, s, None]
            values = np.stack(
                [
                    wall,
                    see * near,
                    see * near * current * arm,
                    see * near * old * arm,
                    see & gate & gun,
                    wall * near * current * arm,
                ],
                axis=2,
            )
            block = np.zeros((len(ids), 5, 15, 6), np.float32)
            block[u, k] = values
            best = block.max(1)
            metric[ids] = best.reshape(-1, 5, 3, 6)
            # Prioritize a ready opponent holding a narrow line; break
            # ties by proximity and alignment. Still no future hits.
            rank = block[:, :, :, 4] + block[:, :, :, 2]
            named = np.where(rank.max(1) > 0, np.take_along_axis(foes, rank.argmax(1), axis=1), -1)
            shooter[ids] = named.reshape(-1, 5, 3)
        print(name, len(ix), checked, flush=True)
        del mesh, scene, tri
    assert np.isfinite(metric).all() and (metric[..., 4] <= metric[..., 0]).all()
    return dict(r=r, v=v, xyz=travel, metric=metric, shooter=shooter, checked=np.asarray(checked))


def inputs(d, h):
    r, v = eligible(h)
    if not CACHE.exists():
        z = extract(d, h, r, v)
        np.savez_compressed(CACHE, **z)
    with np.load(CACHE) as f:
        z = dict(f)
    np.testing.assert_array_equal(z["r"], r)
    np.testing.assert_array_equal(z["v"], v)
    assert z["checked"] > 0
    return z


def design(d, h, z):
    r, v, paths, m = [z[k] for k in ("r", "v", "xyz", "metric")]
    i = np.arange(len(r))
    x = h[:, -1]
    live = x[..., 5] > 0
    side = v // 5
    foes = (1 - side[:, None]) * 5 + np.arange(5)
    valid = live[r[:, None], foes]
    with np.load(OUT / "commitgrid-local.npz") as f:
        ix = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(r, f["r"][ix])
        focus = f["site"][ix]
    now = x[r, v, :3]
    speed = np.linalg.norm(now - h[r, -2, v, :3], axis=1).clip(max=130) / 125
    short = np.linalg.norm(now - h[r, -3, v, :3], axis=1)
    with np.load(OUT / "pressgrid-local.npz") as f:
        c = f["carrier"][r, v]
        dist = f["dist"][r, :, :, v, 0]

    # Preference only expresses momentum at cutoff. Do not condition on
    # whether the player survives, moves, or follows either candidate.
    def preference(lag):
        delta = paths[:, :, :, :2] - now[:, None, None, :2]
        span = np.linalg.norm(delta, axis=3, keepdims=True)
        direction = (delta / span.clip(min=1)).mean(2)
        yaw = np.deg2rad(h[r, -1 - lag, v, 3])
        heading = np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
        step = h[r, -1 - lag, v, :2] - h[r, -3 - lag, v, :2]
        progress = (dist[:, :, 1 - lag // 2] - dist[:, :, 2 - lag // 2]).clip(-250, 250) / 250
        motion = step / np.linalg.norm(step, axis=1, keepdims=True).clip(min=160)
        score = (direction * (0.6 * heading + motion)[:, None]).sum(2) + 0.35 * progress
        score[i, focus] += 0.15
        return score.argmax(1), np.ptp(score, axis=1)

    preferred, margin = preference(0)
    previous, _ = preference(2)
    other = 1 - preferred
    diff = np.linalg.norm(paths[i, 0, -1] - paths[i, 1, -1], axis=1)
    fork = diff >= 180
    old_speed = np.linalg.norm(h[r, -3, v, :3] - h[r, -5, v, :3], axis=1).clip(max=250) / 250
    clip = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1]
    flash = np.load(OUT / "flashleft-local.npy")[:, -1]
    can = (clip[..., 0] >= 4) & (clip[..., 1] > 0) & (clip[..., 2] == 0) & (flash <= 0)
    shots = np.load(OUT / "fireclock-local.npz")["counts"].any(1)
    steps = np.load(OUT / "demosound-local.npz")["events"][:, -4:, :, 1, 0].any(1)
    prior = np.load(OUT / "pastview-local.npz")["possible"][:, -5:-1].any(1)
    seen = (prior | prior.swapaxes(1, 2))[r[:, None], v[:, None], foes] & valid
    facing = np.exp(-degrees(x) / 18)
    them = facing[r[:, None], foes, v[:, None]]
    own = facing[r[:, None], v[:, None], foes]
    gap = np.linalg.norm(now[:, None] - x[r[:, None], foes, :3], axis=2)
    old = np.linalg.norm(h[r, -3, v, :3][:, None] - h[r[:, None], -3, foes, :3], axis=2)
    near = np.exp(-gap / 700) * valid
    approach = ((old - gap) / 400).clip(-1, 1) * near
    distance = near.max(1)
    enemy_shot = (shots[r[:, None], foes] & valid).any(1)
    base = np.c_[
        side,
        live[r, :5].sum(1) / 5,
        live[r, 5:].sum(1) / 5,
        d.seconds.to_numpy()[r] / 100,
        x[r, v, 5] / 100,
        x[r, v, 7] / 5000,
        c,
        can[r, v],
        flash[r, v] > 0,
        shots[r, v],
        enemy_shot,
        steps[r, v],
        seen.any(1),
        speed,
        short.clip(max=250) / 250,
        old_speed,
        distance,
        distance**2,
        near.sum(1),
        (near * them).max(1),
        (near * own).max(1),
        (near * them * own).max(1),
        (near * them * can[r[:, None], foes]).max(1),
        approach.max(1),
        fork,
        margin / 2,
        (preferred == focus),
    ]
    chosen = m[i, preferred]
    alt = m[i, other]
    turn = m[:, 3:].max(1)
    straight = m[:, 2]

    def terrain(score):
        return np.c_[score[:, :, 0].max(1), score[:, :, 1], score[:, :, 1].max(1) * speed]

    def shot(score, channel=2):
        return np.c_[score[:, :, channel], score[:, :, channel].max(1) * speed]

    def block(score):
        return np.c_[terrain(score), shot(score)]

    course = np.c_[base, block(straight)]
    motion = np.c_[course, block(turn)]
    designs = dict(current=base, straight=course, motion=motion)
    extra = dict(
        geometry=terrain(chosen),
        chosen=block(chosen),
        other=block(alt),
        team=block(m[i, focus]),
        dry=np.c_[chosen[:, :, 0], shot(chosen, 5)],
        lag=np.c_[terrain(chosen), shot(chosen, 3)],
        earlier=block(m[i, previous]),
        both=np.c_[block(chosen), block(alt)],
    )
    hard = chosen[:, :, 4].any(1)
    threat = alt[:, :, 4].any(1)
    simple = m[:, 2:, :, 4].any((1, 2))
    disagreement = (preferred != previous) & fork
    masks = dict(
        T=side == 0,
        CT=side == 1,
        fork=fork,
        changed=disagreement,
        moving=short >= 100,
        slow=short < 60,
        no_prior=~seen.any(1),
        hidden_turn=~simple,
        chosen_only=hard & ~threat,
        opposite_only=threat & ~hard,
    )
    info = dict(
        chosen=preferred,
        other=other,
        team=focus,
        earlier=previous,
        forward=np.full(len(r), 2),
        fast=short >= 100,
        simple=simple,
        fork=fork,
        hard=hard,
        alt=threat,
    )
    return designs, extra, masks, info


def labels(z):
    r, v = z["r"], z["v"]
    raw = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[..., 0]
    first = np.full(len(raw), 999)
    when = np.where(raw[:, I, J] > 0, raw[:, I, J], 999)
    first[:] = when.min(1)
    enemy = (1 - v[:, None] // 5) * 5 + np.arange(5)
    t = raw[r[:, None], enemy, v[:, None]]
    tick = np.where(t > 0, t, 999).min(1)
    hit = tick <= 192
    y = hit & (tick == first[r])
    return y, hit, tick, raw, first


def logistic(x, y, a, b, offset):
    """Small penalized logit with an optional common control offset."""
    u = x[a]
    start = offset[a]
    w = np.zeros(u.shape[1])
    penalty = np.full(len(w), 3.0)
    penalty[0] = 0.001
    for _ in range(25):
        p = expit(start + u @ w)
        g = u.T @ (p - y) + penalty * w
        if np.max(np.abs(g)) < 0.0001:
            break
        f = u.T @ ((p * (1 - p))[:, None] * u) + np.diag(penalty)
        step = np.linalg.solve(f, g)
        w -= step / max(1, np.max(np.abs(step)) / 4)
    else:
        raise ValueError("logit not converged")
    return offset[b] + x[b] @ w, start + u @ w


def fit(d, n, r, y, tick, designs, extra):
    # Match controls exactly. Fit baseline logits on the training part
    # of each split, then fit candidate additions with that frozen offset.
    common = {k: np.column_stack([np.ones(len(r)), v]) for k, v in designs.items()}
    blocks = {k: np.column_stack([np.ones(len(r)), v]) for k, v in extra.items()}
    pred = {k: np.full(len(r), np.nan) for k in common | blocks}
    pred["lead_motion"] = np.full(len(r), np.nan)
    for it, (train, test) in enumerate(partners(d, np.arange(len(d)), n, "both", True)):
        a, b = np.flatnonzero(train[r]), np.flatnonzero(test[r])
        if not len(b):
            continue
        assert np.isnan(pred["current"][b]).all()
        tr = y[a].astype(float)
        offset = np.full(len(y), np.log(tr.mean() / (1 - tr.mean())))
        for key, x in common.items():
            s, t = logistic(x, tr, a, b, offset)
            pred[key][b] = expit(s)
            if key == "motion":
                hold = np.zeros(len(y))
                hold[a], hold[b] = t, s
                late = tr * (tick[a] >= 64)
                late_offset = np.full(len(y), np.log(late.mean() / (1 - late.mean())))
                pred["lead_motion"][b] = expit(logistic(x, late, a, b, late_offset)[0])
        for key, x in blocks.items():
            pred[key][b] = expit(logistic(x, tr, a, b, hold)[0])
        if it % 20 == 0:
            print("held", it, len(a), len(b), flush=True)
    assert all(np.isfinite(q).all() for q in pred.values())
    return pred


@lru_cache(maxsize=32)
def draws(n):
    return np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=5000)


def interval(d, r, diff):
    out = {}
    for key in ("event", "series"):
        g = pd.factorize(d[key].to_numpy()[r])[0]
        mass = np.bincount(g)
        value = np.bincount(g, diff)
        n = len(mass)
        out[key] = n
        out[key + "_up"] = (value > 0).sum()
        if n > 1:
            w = draws(n)
            out[key + "_low"], out[key + "_high"] = np.quantile((w @ value) / (w @ mass), [0.025, 0.975])
    return out


def check_agreement(d, z, info, pred, mask, use, source, y, hit, step, right, named, control):
    """Keep the original first forward alert. Rejected calls never move later.

    The matched control is a retrospective coverage comparison of held-out
    probabilities, ranked within clock, team side and development cohort.
    Reweight fixed choices by whole events/series for uncertainty in precision.
    """
    r, v = z["r"][use], z["v"][use]
    q = pred[control][use]
    groups = np.column_stack([d.seconds.to_numpy()[r], v // 5, mask["core"][use]])
    blocks = pd.DataFrame(groups).groupby([0, 1, 2]).indices.values()
    out = []
    # A later projected opening might preferentially buy the viewer time,
    # even when the exact pair is no more likely to deal the next damage.
    delayed = z["metric"][use, 2, 0, 4] == 0
    flags = {"delayed": delayed}
    for alternative in ["chosen", "other", "team", "turn"]:
        path = np.broadcast_to([3, 4], (len(use), 2)) if alternative == "turn" else info[alternative][use, None]
        hard = z["metric"][use[:, None], path, :, 4] > 0
        pick = z["shooter"][use[:, None], path]
        flags[alternative] = (hard & (pick == source[use, None, None])).any((1, 2))
        flags[alternative + "_delayed"] = delayed & flags[alternative]
    for alternative, flag in flags.items():
        if control == "lead_motion" and alternative not in {"chosen", "team", "team_delayed", "other"}:
            continue
        matched = np.zeros(len(use), bool)
        for ix in blocks:
            n = flag[ix].sum()
            if alternative.endswith("_delayed"):
                ix = ix[delayed[ix]]
            matched[ix[np.argsort(-q[ix], kind="stable")[:n]]] = True
        assert flag.sum() == matched.sum()
        for model, sel in dict(agreed=flag, matched=matched, rejected=~flag).items():
            if not sel.any():
                continue
            result = {}
            if model == "agreed":
                result["gain"] = named[sel].mean() - named[matched].mean()
                late = named & (step >= 64)
                result["lead1_gain"] = late[sel].mean() - late[matched].mean()
                for key in ("event", "series"):
                    g = pd.factorize(d[key].to_numpy()[r])[0]
                    size = len(np.unique(g))
                    w = draws(size)

                    def precision(which, label, g=g, w=w):
                        total = w @ np.bincount(g, which)
                        good = w @ np.bincount(g, which & label)
                        return good / np.where(total > 0, total, np.nan)

                    result[key] = size
                    for prefix, label in [("", named), ("lead1_", late)]:
                        result[prefix + key + "_low"], result[prefix + key + "_high"] = np.nanquantile(
                            precision(sel, label) - precision(matched, label), [0.025, 0.975]
                        )
            out.append(
                dict(
                    task="gate" if control == "motion" else "leadcontrol",
                    scope=alternative,
                    model=model,
                    n=sel.sum(),
                    first=y[use][sel].sum(),
                    any_hit=hit[use][sel].sum(),
                    rate=y[use][sel].mean(),
                    pred=q[sel].mean(),
                    named_hit=right[sel].sum(),
                    named_first=named[sel].sum(),
                    named_lead1=(named & sel & (step >= 64)).sum(),
                    no_hit=(~hit[use][sel]).sum(),
                    lead=np.median(step[sel & named]) / 64 if (sel & named).any() else np.nan,
                    **result,
                )
            )
    return out


def report(d, z, pred, mask, info, y, hit, tick, raw):
    r, v = z["r"], z["v"]
    metric = z["metric"]
    i = np.arange(len(r))
    out = []
    for scope, use in mask.items():
        if not use.any():
            continue
        loss = {k: (p[use] - y[use]) ** 2 for k, p in pred.items()}
        pairs = [
            ("straight", "current"),
            ("motion", "straight"),
            ("geometry", "motion"),
            ("both", "motion"),
            ("both", "chosen"),
        ]
        pairs += [
            ("chosen", ref) for ref in ["current", "motion", "geometry", "other", "team", "earlier", "lag", "dry"]
        ]
        for key, ref in pairs:
            value = loss[ref] - loss[key]
            out.append(
                dict(
                    task="victim",
                    scope=scope,
                    model=key,
                    ref=ref,
                    n=use.sum(),
                    first=y[use].sum(),
                    any_hit=hit[use].sum(),
                    rate=y[use].mean(),
                    pred=pred[key][use].mean(),
                    base=loss[ref].mean(),
                    brier=loss[key].mean(),
                    gain=value.mean(),
                    **interval(d, r[use], value),
                )
            )
    # One earliest ready, unflashed, within-15-degree opportunity per
    # round. Break same-clock ties by strongest current geometric score.
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    for key in ["chosen", "other", "forward", "team", "earlier"]:
        path = info[key]
        m = metric[i, path]
        rank = m[:, :, 4] + m[:, :, 2]
        sample = rank.argmax(1)
        source = z["shooter"][i, path, sample].astype(int)
        hard = m[:, :, 4].any(1)
        for scope, gate in dict(all=r >= 0, fast=info["fast"], new=~info["simple"], fork=info["fork"]).items():
            u = np.flatnonzero(hard & gate)
            if not len(u):
                continue
            assert (source[u] >= 0).all() and (source[u] // 5 != v[u] // 5).all()
            order = u[np.lexsort((v[u], -rank.max(1)[u], sec[u], group[u]))]
            use = order[np.unique(group[order], return_index=True)[1]]
            step = raw[r[use], source[use], v[use]]
            right = (step > 0) & (step <= 192)
            named = right & y[use] & (step == tick[use])
            if scope == "all" and key == "forward":
                for control in ["motion", "lead_motion"]:
                    out.extend(
                        check_agreement(d, z, info, pred, mask, use, source, y, hit, step, right, named, control)
                    )
            out.append(
                dict(
                    task="alert",
                    scope=scope,
                    model=key,
                    n=len(use),
                    first=y[use].sum(),
                    any_hit=hit[use].sum(),
                    rate=y[use].mean(),
                    pred=pred["motion"][use].mean(),
                    named_hit=right.sum(),
                    named_first=named.sum(),
                    named_lead1=(named & (step >= 64)).sum(),
                    no_hit=(~hit[use]).sum(),
                    lead=np.median(step[named]) / 64 if named.any() else np.nan,
                )
            )
    return pd.DataFrame(out)


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    z = inputs(d, h)
    designs, extra, masks, info = design(d, h, z)
    r = z["r"]
    masks = dict(all=r >= 0, core=r < n, extra=r >= n, **masks)
    y, hit, tick, raw, _ = labels(z)
    pred = fit(d, n, r, y, tick, designs, extra)
    out = report(d, z, pred, masks, info, y, hit, tick, raw)
    out.round(10).to_csv(OUT / "edgepath.csv", index=False)
    print(out.query("scope=='all'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
