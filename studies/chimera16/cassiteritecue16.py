"""Cassiterite. Do reachable lines of fire name the participants in the next kill?

Fixed primary. At Cerussite's quiet development clocks score the predicted
unordered T/CT kill pair including none. A unique first opposing gun kill
must occur within 320 ticks and no gun discharge or opposing HP loss may
occur at ticks 1..127. Earlier activity, ties and no kill are negatives.
Use the exact same Lazulite Corridor clock for both models to isolate
pair choice. Compare opening a potential line of fire (Peek) against
Cerussite Passage with access to the same ground probes but no sight
checks (Range). Assess all strict held clocks by summed Brier. Everything
else is exploratory. No independent evaluation.

For each live player take a directed walk on the static navigation graph
to nearby nodes: one center per octant and path length band, chosen for
proximity to 140, 310 or 525 units and the octant center. Require the root
within 180 units and a combined entry plus route cost <=700. Check an eye
ray from each destination to each current enemy's eye against static walls
and current smoke ellipsoids. No knowledge of where anyone actually goes.
The landmark already excludes gunfire and hostile damage in the preceding
second, requires two survivors on each team and a pair within 1200 units.
All estimates are for retrospective spectator analysis. Navigation is
approximate, especially on layered maps and through one-way routes.
Rays and alignment do not establish visibility, perception or intent.

All pair forecasts control for the earlier Passage estimate of direct
and route proximity, vertical separation, geometry, smoke, speed, gear,
health, aim, closure and projected lines from previous velocity. Range
also includes radial reach over probes, half-second movement and heading
toward them, with no visibility check at the new destinations. Peek adds
the closest reachable eye ray, count and distance-weighted clearance,
and whether a probe is still possible at >400 units. Wall omits smoke.
Fade drops current smoke aged >=17s, assuming a 20.5s lifetime (Iroko)
and a 3.5s warning. Only smoke starts and ends known by the pause enter.
Wall, Fade and Peek all have the same number of opening features.
Swap moves the new opening features to another live T and CT. Align
adds relative yaw to the stationary target, the target's yaw to the
destination, and how closely prior motion and yaw favor the opening.
Back reverses the movement premium. Crowd distinguishes probes exposing
a player to additional opponents. Shared uses maximum access and aim
by a second ally against the same target. Shift relinks that ally to a
different opponent. Motion and heading use horizontal directions only.
Timing changes and follow-up directions are secondary analyses.

Fit conditional pair logits only on training kills satisfying the lead
rule. For direction use all unique first opposing gun kills within 320
ticks in the training folds, even before 128. Keep conditional directions
fixed across pair comparisons. Compare the Cerussite Broad direction
prior, pair-specific aim and readiness (Direct) and new sightline terms
including wrong-assignment control. Apply each fit to every test pair,
marginalizing unconditional predictions over all live players. Conditional
diagnostics on observed kills and pairs never feed the forecasts.
Strict holds out event, teams and map. Teams allows shared map, Maps
excludes only map. Panels overlap. Positive gain means lower Brier.
Intervals use 10,000 whole-series draws with predictions held fixed.
Alerts use first qualifying pause per round at each threshold. Examples
are chosen to illustrate different outcomes.
In Clock and Joint rows Passage uses the original Corridor timing,
and other variants append pooled blocks to those timing inputs using
the same training-fold Newton update. Fixed always uses Corridor.
Direction comparisons change the killer-side model while keeping
Shared pair forecasts and Corridor timing. Conditional and Given_pair
are diagnostics. Conditional evaluates only qualifying kills, while
Given_pair also selects the observed pair for the killer-side score.

Matched looks for one player with two currently wall-blocked enemy
pairs within 1500, only one exposing a probe. Require comparable Range
probabilities within a factor two, and absolute vertical differences
within 120 units. Close matches direct and navigation lengths to within
250 each, Wide 500. Choose the largest weaker probability per pause.
Correct and Other count first qualifying kills on the open or blocked
pair. Rate and Prob are their observed and predicted margins over all
matches. Low and High bound the residual difference. Distances are
open minus blocked. Examples may be negative cases. No external confirmation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from cerussitecue16 import C, T, data, design, first, labels, plans, role_map, routes, sample, timing
from ebonycue16 import events
from edgepick16 import fit
from history16 import OUT
from irokocue16 import logistic
from pairpaths16 import graph
from peonycue16 import slot
from scheelitecue16 import shift
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit, softmax
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from tidetail16 import intervals

ROOT = Path.home() / ".awpy"


def fan(name):
    tree, adj = graph(ROOT / "navs" / f"de_{name}.json")
    pt = tree.data.astype("f")
    cost = dijkstra(adj, limit=640)
    a, b = np.where((cost > 35) & (cost <= 640))
    delta = pt[b, :2] - pt[a, :2]
    dist = cost[a, b]
    heading = np.arctan2(delta[:, 1], delta[:, 0]) * 4 / np.pi
    octant = np.rint(heading).astype(int)
    ring = np.searchsorted([210, 410], dist)
    cell = 8 * ring + octant % 8
    quality = np.abs(dist - np.array([140, 310, 525])[ring]) + 60 * np.abs(heading - octant)
    best = np.full((len(pt), 24), np.inf)
    np.minimum.at(best, (a, cell), quality)
    use = quality == best[a, cell]
    target = np.full(best.shape, -1)
    target[a[use], cell[use]] = b[use]
    walk = np.where(target >= 0, cost[np.arange(len(pt))[:, None], target], np.inf).astype("f")
    return tree, pt[target], walk


def aged(frame, smoke):
    active = events(frame)
    active = active[(active[:, 1] < 23) & (active[:, 6] == 0)]
    rows = active[:, 0].astype(int)
    count = np.bincount(rows, minlength=len(frame))
    np.testing.assert_array_equal(count, np.isfinite(smoke[:, :, 0]).sum(1))
    keep = active[active[:, 1] < 17]
    ids = keep[:, 0].astype(int)
    k = np.argsort(ids, kind="stable")
    ids = ids[k]
    start = np.cumsum(np.bincount(ids, minlength=len(frame)))
    offset = np.arange(len(ids)) - np.r_[0, start[:-1]][ids]
    faded = np.full_like(smoke, np.nan)
    faded[ids, offset] = keep[k, 3:6] + [0, 0, 60]
    return faded


def probes(z):
    pos = z["snap"]
    past = z["pos"][:, -5, :, :2]
    n = len(pos)
    frame = z["frame"]
    smoke = clouds(frame)
    assert len(smoke) == n
    faded = aged(frame, smoke)
    eye = pos[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * pos[:, :, 11]
    speed = (pos[:, :, :2] - past) / 125
    speed /= np.linalg.norm(speed, axis=-1, keepdims=True).clip(min=1)
    yaw = np.deg2rad(pos[:, :, 3])
    heading = np.stack([np.cos(yaw), np.sin(yaw)], axis=2)
    output = np.zeros((n, 10, 5, 22), np.float32)
    for name, ix in frame.groupby("map").indices.items():
        tree, endpoints, walk = fan(name)
        tri = np.fromfile(ROOT / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        frame_id, actor = np.where(z["live"][ix])
        for start in range(0, len(actor), 1500):
            subset = slice(start, start + 1500)
            r = ix[frame_id[subset]]
            i = actor[subset]
            j = 5 * (i[:, None] < 5) + np.arange(5)
            active = z["live"][r[:, None], j]
            gap, node = tree.query(pos[r, i, :3])
            length = gap[:, None] + walk[node]
            destination = endpoints[node].copy()
            step = destination[:, :, :2] - pos[r, i, None, :2]
            step /= np.linalg.norm(step, axis=2, keepdims=True).clip(min=1)
            walking = (speed[r, i, None] * step).sum(2)
            watching = (heading[r, i, None] * step).sum(2)
            destination[:, :, 2] += 64 - 18 * pos[r, i, 11, None]
            valid = (gap[:, None] < 180) & (length <= 700)
            other = eye[r[:, None], j]
            a, b, c = np.where(valid[:, :, None] & active[:, None])
            src = destination[a, b]
            dst = other[a, c]
            rays = clear(scene, src, dst)
            walls = np.zeros((len(r), 24, 5), bool)
            walls[a, b, c] = rays
            use = np.flatnonzero(rays)
            vanish = np.zeros_like(walls)
            vanish[a[use], b[use], c[use]] = ~obscured(faded, r[a[use]], src[use], dst[use])
            rays[use] &= ~obscured(smoke, r[a[use]], src[use], dst[use])
            ok = np.zeros(walls.shape, bool)
            ok[a, b, c] = rays
            assert not (ok & ~vanish).any()
            delta = other[:, None, :, :2] - destination[:, :, None, :2]
            reach = np.linalg.norm(delta, axis=3)
            delta /= reach[:, :, :, None].clip(min=1)
            mine = (delta * heading[r, i, None, None]).sum(3)
            held = -(delta * heading[r[:, None], j][:, None]).sum(3)
            mine = np.exp(15 * (mine - 1))
            held = np.exp(15 * (held - 1))
            value = np.exp(-length / 360)[:, :, None] * valid[:, :, None]
            opening = ok * value
            centered = opening * mine
            danger = opening * held
            forward = opening * (1 + walking[:, :, None]) * 0.5
            reverse = opening * (1 - walking[:, :, None]) * 0.5
            toward = opening * (1 + watching[:, :, None]) * 0.5
            alone = ok.sum(2, keepdims=True) == 1

            def best(v):
                return v.max(1)

            near = value * np.exp(-reach / 500)

            def towards(m, near=near):
                return near * (0.5 + 0.5 * m[:, :, None])

            stats = [
                best(near),
                near.sum(1) / 8,
                best(towards(walking)),
                best(towards(watching)),
                best(walls * value),
                best(opening),
                opening.sum(1) / 8,
                best(opening * (length[:, :, None] > 400)),
                best(centered),
                best(danger),
                best(forward),
                best(reverse),
                best(toward),
                best(opening * alone),
                best(opening * ~alone),
                best(danger * ~alone),
                best(forward * held),
                (walls * value).sum(1) / 8,
                best(walls * value * (length[:, :, None] > 400)),
                best(vanish * value),
                (vanish * value).sum(1) / 8,
                best(vanish * value * (length[:, :, None] > 400)),
            ]
            output[r, i] = np.stack(stats, axis=2) * active[:, :, None]
        print(name, len(ix), flush=True)
        del mesh, scene, tri
    assert np.isfinite(output).all()
    return output


def features(z, f, stats, previous):
    n = len(z["r"])
    a = stats[:, T, C - 5]
    b = stats[:, C, T]
    u, v = a.transpose(2, 0, 1), b.transpose(2, 0, 1)
    valid = z["available"]
    peer_t = shift(z["live"][:, :5])
    peer_c = shift(z["live"][:, 5:])
    swap = peer_t[:, T] * 5 + peer_c[:, C - 5]
    row = np.arange(n)[:, None]

    def pack(*terms):
        return np.stack(terms, axis=2).astype("f") * valid[:, :, None]

    def high(idx):
        return np.maximum(u[idx], v[idx])

    def low(idx):
        return np.minimum(u[idx], v[idx])

    def relink(data):
        return data[row, swap]

    near = pack(high(0), low(0), high(1), low(1), high(2), high(3), high(2) * low(2))
    eye = pack(high(5), low(5), high(6), low(6), high(7), high(5) * high(0))
    wall = pack(high(4), low(4), high(17), low(17), high(18), high(4) * high(0))
    fade = pack(high(19), low(19), high(20), low(20), high(21), high(19) * high(0))
    wrong = relink(eye)

    def align(k):
        return pack(high(k), low(k), high(8), high(9), high(12), low(12), np.maximum(u[k] * u[9], v[k] * v[9]))

    active = align(10)
    back = align(11)
    crowd = pack(high(13), high(14), high(15), low(14))
    # For an actor advancing, would a second ally have access to that
    # same opponent? Allow the helper to move or hold against the enemy.
    i = np.arange(10)[:, None]
    j = (i < 5) * 5 + np.arange(5)
    hold = stats[:, j, i % 5]
    helpful = np.maximum(stats[..., 8], hold[..., 9])
    arrive = np.maximum(stats[..., 5], hold[..., 5])

    def best(x):
        a = x.reshape(n, 2, 5, 5)
        peak = a.max(2, keepdims=True)
        second = np.partition(a, -2, axis=2)[:, :, -2:-1]
        return np.where(peak == a, second, peak).reshape(n, 10, 5)

    ally = best(helpful)
    lines = best(arrive)

    def support(wrong):
        enemy_c = peer_c[:, C - 5] if wrong else C - 5
        enemy_t = peer_t[:, T] if wrong else T
        ta = ally[row, T, enemy_c]
        ca = ally[row, C, enemy_t]
        tr = lines[row, T, enemy_c]
        cr = lines[row, C, enemy_t]
        help_t = np.maximum(u[8], v[9])
        help_c = np.maximum(v[8], u[9])
        return pack(ta + ca, tr + cr, ta * help_t + ca * help_c, high(5) * (tr + cr), high(5) * (ta + ca)), pack(
            ta - ca, tr - cr, ta * help_t - ca * help_c
        )

    shared, more = support(False)
    shifted, _ = support(True)
    blocks = dict(
        passage=(),
        range=(near,),
        wall=(near, wall),
        fade=(near, fade),
        swap=(near, wrong),
        peek=(near, eye),
        align=(near, eye, active),
        back=(near, eye, back),
        crowd=(near, eye, active, crowd),
        shared=(near, eye, active, crowd, shared),
        shift=(near, eye, active, crowd, shifted),
    )
    times = {}

    def pool(x):
        return np.c_[x.max(1), x.sum(1)]

    for key in ["passage", "range", "wall", "peek", "fade", "align", "shared"]:
        times[key] = np.column_stack([previous, *[pool(h) for h in blocks[key]]])
    # Signed inputs for T winning this fight. Use current state under
    # every role, with prospective openings only in the augmented fits.
    s = f["state"][:, :25]
    direct = pack(
        s[..., 2] - s[..., 3],
        s[..., 7] - s[..., 8],
        s[..., 9] - s[..., 10],
        s[..., 11] - s[..., 12],
        s[..., 16] - s[..., 17],
        s[..., 18] - s[..., 19],
        s[..., 20] - s[..., 21],
        s[..., 22] - s[..., 23],
        s[..., 24] - s[..., 25],
        u[0] - v[0],
        u[2] - v[2],
    )
    entry = pack(
        u[5] - v[5],
        u[6] - v[6],
        u[8] - v[8],
        v[9] - u[9],
        u[10] - v[10],
        u[13] - v[13],
        u[14] - v[14],
        v[15] - u[15],
        v[16] - u[16],
    )
    add = np.concatenate([entry, more], axis=2)
    direction = dict(
        direct=direct, extended=np.concatenate([direct, add], 2), other=np.concatenate([direct, relink(add)], 2)
    )
    z.update(opening=high(5), opening_t=u[5], opening_c=v[5], held_t=v[9], held_c=u[9], steps=high(0))
    return blocks, times, direction


def targets(z, y):
    k = z["killer"]
    v = z["victim"]
    pair = np.where(k < 5, k * 5 + v - 5, v * 5 + k - 5)
    observed = (z["when"] <= 320) & ((z["kill"] == z["when"][:, None, None]).sum((1, 2)) == 1)
    assert (observed & y["wait"] == y["kill"]).all()
    truth = (np.arange(25) == pair[:, None]) & y["kill"][:, None]
    assert (truth.sum(1) == y["kill"]).all() and z["available"][truth].all()
    return pair, observed, truth


def rank(z, y, common, blocks, cv, truth):
    valid = z["available"]
    pred = {}
    # Collapse to the observed 1163 qualifying pairs for fitting only.
    # Every live pair at each test pause still gets a score.
    for key, extra in blocks.items():
        x = np.concatenate([common, *extra], axis=2)
        tr = x[y["kill"]]
        v = valid[y["kill"]]
        response = truth[y["kill"]]
        p = np.zeros_like(valid, dtype=float)
        for train, test in cv:
            use = train[y["kill"]]
            beta = fit(tr[use], v[use], response[use])
            p[test] = softmax(np.where(valid[test], x[test] @ beta, -np.inf), axis=1)
        np.testing.assert_allclose(p.sum(1), 1)
        pred[key] = p
    return pred


def directions(z, obs, pair, lanes, direction, cv):
    n = len(pair)
    priors = {"broad": None, **direction}
    out = {tag: np.zeros((n, 25)) for tag in priors}
    for train, test in cv:
        use = train & obs
        p = pair[use]
        row = np.arange(len(p))
        slots = lanes[use]
        main = slots[row, T[p]] - slots[row, C[p]]
        width = main.shape[1]
        for tag, extra in priors.items():
            inputs = main if extra is None else np.c_[main, extra[use, p]]
            sd = inputs.std(0).clip(min=0.07)
            beta = logistic(np.c_[np.ones(len(row)), inputs / sd], z["killer"][use] < 5, penalty=180.0)
            coef = beta[1:] / sd
            power = lanes[test] @ coef[:width]
            logit = beta[0] + power[:, T] - power[:, C]
            if extra is not None:
                logit += extra[test] @ coef[width:]
            out[tag][test] = expit(logit)
    return out


def scoring(z, y, s, q, w, fatal, rank, side, truth):
    rows = []
    n = len(y["kill"])
    all_ = np.ones(n, bool)
    outcome = role_map(truth.astype(float), (z["killer"] < 5)[:, None])
    law = {key: role_map(p, side["broad"]) for key, p in rank.items()}
    tilted = {key: role_map(rank["shared"], p) for key, p in side.items()}

    def compare(scope, label, target, bank, tests, mask=all_):
        count = mask.sum()
        t = target[mask]
        scores = {}
        for key, dist in bank.items():
            pred = dist[mask]
            assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
            d = pred - t
            if pred.ndim == 2:
                assert pred.sum(1).max() <= 1.000001
                loss = (d * d).sum(1) + d.sum(1) ** 2
                correct = t[np.arange(count), pred.argmax(1)].sum()
            else:
                loss = d * d
                correct = np.nan
            scores[key] = loss, correct, pred.sum() / count
        gain = np.column_stack([scores[a][0] - scores[b][0] for a, b in tests])
        ci = intervals(z["frame"].iloc[mask], np.ones(count) / count, gain)
        for j, (baseline, method) in enumerate(tests):
            error, correct, prob = scores[method]
            rows.append(
                dict(
                    split=s,
                    scope=scope,
                    target=label,
                    base=baseline,
                    model=method,
                    n=count,
                    events=t.sum(),
                    rate=t.sum() / count,
                    prob=prob,
                    correct=correct,
                    previous=scores[baseline][1],
                    brier=error.mean(),
                    reference=scores[baseline][0].mean(),
                    gain=gain[:, j].mean(),
                    series=ci["series_n"][j],
                    up=ci["series_up"][j],
                    low=ci["series_low"][j],
                    high=ci["series_high"][j],
                    leave=ci["series_omit_min"][j],
                )
            )

    timing_tests = [
        ("passage", "range"),
        ("range", "peek"),
        ("passage", "peek"),
        ("wall", "peek"),
        ("peek", "fade"),
        ("peek", "align"),
        ("peek", "shared"),
        ("passage", "shared"),
    ]
    compare("clock", "kill", y["kill"], q, timing_tests)
    compare("clock", "wait", y["wait"], w, timing_tests)
    compare("clock", "late", y["kill"], fatal, timing_tests, y["wait"])
    tests = [
        ("passage", "range"),
        ("range", "peek"),
        ("passage", "peek"),
        ("wall", "peek"),
        ("peek", "fade"),
        ("swap", "peek"),
        ("back", "align"),
        ("peek", "align"),
        ("align", "crowd"),
        ("crowd", "shared"),
        ("shift", "shared"),
        ("peek", "shared"),
        ("passage", "shared"),
    ]
    directions = [("broad", "direct"), ("broad", "extended"), ("direct", "extended"), ("other", "extended")]
    for target, t in outcome.items():
        conditional = {key: l[target] for key, l in law.items()}
        fixed = {key: q["passage"][:, None] * p for key, p in conditional.items()}
        joint = {key: v[:, None] * conditional[key] for key, v in q.items() if key in conditional}
        subset = (
            tests
            if target == "pair"
            else [("range", "peek"), ("passage", "peek"), ("passage", "shared"), ("peek", "shared")]
        )
        compare("fixed", target, t, fixed, subset)
        compare("conditional", target, t, conditional, subset, y["kill"])
        compare("joint", target, t, joint, timing_tests)
        if target != "pair":
            forecast = {key: q["passage"][:, None] * p[target] for key, p in tilted.items()}
            compare("direction", target, t, forecast, directions)
        if target == "pair" and s == "strict":
            wall = (z["available"] & ~z["screen"]).any(1)
            for group, mask in [
                ("non_nuke", z["frame"]["map"].to_numpy() != "nuke"),
                ("blocked", ~wall),
                ("near", np.where(z["available"], z["direct"], np.inf).min(1) < 500),
            ]:
                compare(group, target, t, fixed, [("range", "peek"), ("passage", "shared")], mask)
    actual = truth.argmax(1)
    observed = {key: u[np.arange(n), actual] for key, u in side.items()}
    compare("given_pair", "tside", z["killer"] < 5, observed, directions, y["kill"])
    return rows, law, outcome


def matched(z, y, q, rank, truth):
    rows = []
    n = len(y["kill"])
    idx = np.arange(n)
    d = z["direct"]
    length = d + z["detour"]
    candidate = z["screen"] & z["available"] & (d <= 1500)
    h = rank["range"]
    open_ = z["opening"] > 0
    for label, band in [("close", 250), ("wide", 500)]:
        best = np.zeros(n)
        quick = np.zeros(n, int)
        other = quick.copy()
        for a, b in zip(*np.where(np.triu((T[:, None] == T) | (C[:, None] == C), k=1)), strict=True):
            ok = candidate[:, a] & candidate[:, b] & (open_[:, a] != open_[:, b])
            ok &= (np.abs(d[:, a] - d[:, b]) <= band) & (np.abs(length[:, a] - length[:, b]) <= band)
            ok &= np.abs(z["dz"][:, a] - z["dz"][:, b]) <= 120
            weaker = np.minimum(h[:, a], h[:, b])
            ok &= (weaker * 2 >= np.maximum(h[:, a], h[:, b])) & (weaker > best)
            best[ok] = weaker[ok]
            quick[ok] = np.where(open_[ok, a], a, b)
            other[ok] = np.where(open_[ok, a], b, a)
        take = idx[best > 0]
        i = quick[take]
        j = other[take]
        target = truth[take, i].astype(float) - truth[take, j]
        for key in ["range", "peek", "shared"]:
            p = q["passage"][take] * (rank[key][take, i] - rank[key][take, j])
            count = len(take)
            ci = intervals(z["frame"].iloc[take], np.ones(count) / count, (target - p)[:, None])
            rows.append(
                dict(
                    split="strict",
                    scope="matched",
                    target=label,
                    model=key,
                    n=count,
                    events=int((target != 0).sum()),
                    correct=(target > 0).sum(),
                    other=(target < 0).sum(),
                    rate=target.mean(),
                    prob=p.mean(),
                    residual=(target - p).mean(),
                    low=ci["series_low"][0],
                    high=ci["series_high"][0],
                    series=ci["series_n"][0],
                    distance=np.mean(d[take, i] - d[take, j]),
                    route=np.mean(length[take, i] - length[take, j]),
                )
            )
        if label == "close":
            z["match"] = best > 0
            z["quick"] = quick
            z["other"] = other
    return rows


def examples(z, y, law, q, outcome):
    n = len(y["kill"])
    idx = np.arange(n)
    p = q["peek"][:, None] * law["peek"]["pair"]
    ref = q["range"][:, None] * law["range"]["pair"]
    pick = p.argmax(1)
    prev = ref.argmax(1)

    def info(i, j):
        def steps(cost):
            return round(float(-360 * np.log(cost))) if cost > 0 else -1

        return (
            slot(T[j]),
            slot(C[j]),
            round(float(z["direct"][i, j])),
            round(float(z["direct"][i, j] + z["detour"][i, j])),
            steps(z["opening_t"][i, j]),
            steps(z["opening_c"][i, j]),
            round(float(ref[i, j]), 4),
            round(float(p[i, j]), 4),
        )

    def show(tag, m, guess, alt):
        choices = idx[m]
        if len(choices) == 0:
            return
        i = choices[p[choices, guess[choices]].argmax()]
        fr = z["frame"].iloc[i]
        print(
            tag,
            fr["demo"],
            "round",
            fr["round"],
            "seconds",
            fr["seconds"],
            "row",
            z["absolute"][i],
            "tick",
            z["tick"][i],
            "pair",
            info(i, guess[i]),
            "contrast",
            info(i, alt[i]),
            "lead",
            z["lead"][i],
            "kill",
            slot(z["killer"][i]),
            slot(z["victim"][i]),
            z["when"][i],
            "trade",
            slot(z["who"][i]),
            z["trade"][i],
            "net",
            z["plus"][i],
            z["minus"][i],
            "Twon",
            fr["win"],
        )

    quick = z["quick"]
    other = z["other"]
    correct = outcome["pair"][idx, pick] > 0
    show("matched", z["match"] & (outcome["pair"][idx, quick] > 0), quick, other)
    show("exception", z["match"] & (outcome["pair"][idx, other] > 0), quick, other)
    calls = np.zeros(n, bool)
    calls[first(z, p.max(1), 0.10)] = True
    show("switch", calls & correct & (pick != prev), pick, prev)
    show("traded", calls & correct & y["trade"], pick, prev)
    show("miss", calls & ~correct & y["kill"] & (pick != prev), pick, prev)
    show("early", calls & ~y["wait"] & (z["when"] <= 320), pick, prev)


def alerts(z, y, q, law, outcome):
    rows = []
    n = len(z["r"])
    for model in ("passage", "range", "peek", "align"):
        for target, thresholds in [
            ("clock", [0.2, 0.3, 0.4]),
            ("pair", [0.08, 0.10, 0.15, 0.2, 0.25]),
            ("shooter", [0.08, 0.12, 0.15]),
            ("duel", [0.05, 0.10, 0.15]),
        ]:
            if target == "clock":
                pred = q[model][:, None]
                event = y["kill"][:, None]
            else:
                pred = q[model][:, None] * law[model][target]
                event = outcome[target]
            prob = pred.max(1)
            correct = event[np.arange(n), pred.argmax(1)] > 0
            for cut in thresholds:
                ix = first(z, prob, cut)
                if not len(ix):
                    continue
                hit = np.zeros(n, bool)
                hit[ix] = correct[ix]
                rows.append(
                    dict(
                        split="strict",
                        scope="calls",
                        target=target,
                        model=model,
                        threshold=cut,
                        n=len(ix),
                        events=hit.sum(),
                        rate=correct[ix].mean(),
                        prob=prob[ix].mean(),
                        miss=len(ix) - hit.sum(),
                        early=int((~y["wait"][ix]).sum()),
                        other=int((y["kill"][ix] & ~correct[ix]).sum()),
                        action=np.median(z["lead"][hit]) / 64 if hit.any() else np.nan,
                        time=np.median(z["when"][hit]) / 64 if hit.any() else np.nan,
                        held=(hit & y["held"]).sum(),
                        trade=(hit & y["trade"]).sum(),
                        won=(hit & y["won"]).sum(),
                    )
                )
    return rows


def main():
    z, f = sample()
    y = labels(z)
    forms, x, _ = design(z, f)
    extra = routes(z, f)
    common = data(z, f, extra)[1]["passage"]
    pair, obs, truth = targets(z, y)
    stats = probes(z)
    blocks, times, direction = features(z, f, stats, extra["corridor"][1])
    rows = []
    for s, cv in plans(z).items():
        q, w, fatal = timing(x, y, times, cv)
        side = directions(z, obs, pair, forms["lanes"], direction, cv)
        pred = rank(z, y, common, blocks, cv, truth)
        values, law, outcome = scoring(z, y, s, q, w, fatal, pred, side, truth)
        rows += values
        if s == "strict":
            rows += matched(z, y, q, pred, truth)
            rows += alerts(z, y, q, law, outcome)
            examples(z, y, law, q, outcome)
        print(s, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cassiteritecue.csv", index=False, float_format="%.10g")
    sel = (
        (df.target == "pair")
        & (df.scope.isin(["fixed", "conditional", "joint"]))
        & ((df.base == "range") | (df.split == "strict"))
    )
    print(
        df.loc[
            sel, ["split", "scope", "base", "model", "brier", "reference", "gain", "low", "high", "previous", "correct"]
        ]
        .round(7)
        .to_string(index=False)
    )
    call = (df.scope == "calls") & (df.model == "peek")
    print(
        df.loc[call, ["target", "threshold", "n", "events", "rate", "prob", "action", "time", "early", "other"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
