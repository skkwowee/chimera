"""Cerussite. Can a teammate actually reach the wounded player's line?

At Lazulite's +32-tick preplant-injury landmark, score every surviving
teammate of the injured player. Both sides alive, round ongoing.
All predictions use public roster counts, friendly telemetry and potential
reports only. A
gun cue is a 30-degree yaw bin of possible discharges in the eight ticks
ending at impact, 2000 units, suppressing local friendly matches.
Step uses 1100 units. No proof of audibility, perception or communication.
Clip/no reload proxies readiness. Screen estimates stop at +16.

Primary is the strict held summed squared error per injury for the name
of the first teammate to deal gun HP to the original attacker during
ticks 1..320 after the pause. Name is a collection of marginal forecasts,
not constrained to sum to one. Ties in first hits count for neither slot.
A missing response is negative for every candidate, including if the
attacker has already died. Opponent identity is used only in labels. Inputs use friendly team
telemetry and estimated cues. Late adds no personal gunshot or either
direction of gun damage in the first 63 ticks. Durable adds net positive
attrition for the injured side continuously at +3 through +5 seconds,
freezing counts at round end.

The reach proxy takes directed shortest paths to the injury position
or to the nearest reachable candidate with a clear ray to its torso
height. Candidates are the 24 nearest nav centers at each end. Current
direct access costs zero. Static geometry ignores smoke and moving doors.
Free uses the same candidates without graph costs. Arc evaluates shared
lines from the helper now and the injury origin to imaginary points
along the rounded earlier report. Back reverses it. This tests geometry,
not whether the injured ally is currently alive or held that same angle.

Score and contrast gains are reductions in summed Brier loss per injury.
Matched pairs are other helpers at the same injury and similar straight
distance. Gains there are differences in success rates, subtracting the
fitted difference when a reference is given. Moderation compares quiet
helpers who newly aligned vs those already aligned, across short vs long
access while blocked, using held path residuals. First alerts retain
one call per round, other counts nearest-helper successes at that clock.
Series intervals resample fixed predictions. Secondary analyses are
exploratory. A fast route may expose the helper to damage as well.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from apatiteview16 import cosine, wrap
from camelliaview16 import first
from dahliaview16 import forecast, norm
from forkangle16 import Angles
from foxgloveview16 import matrix
from history16 import OUT, development
from lazuliteview16 import assemble, outcomes
from pairpaths16 import graph
from rotateroute16 import bootstrap
from scipy.sparse.csgraph import dijkstra
from sight16 import clear


def labels(d, t, b, k):
    raw = np.load(OUT / "popfire-local.npz")["events"]
    j = t["j"]
    r = t["r"]
    clock = t["clock"]
    # Recover original attacker for outcome attribution only.
    events = raw[
        (raw[:, 5] == 0)
        & (raw[:, 4] == 1)
        & (raw[:, 2] >= 0)
        & (raw[:, 3] >= 0)
        & (raw[:, 2] // 5 != raw[:, 3] // 5)
        & (raw[:, 6] > 0)
    ]
    address = (events[:, 0] * 1000000 + events[:, 1]) * 10 + events[:, 3]
    ix = address.argsort()
    expected = (r * 1000000 + clock - 32) * 10 + j
    e = ix[np.searchsorted(address[ix], expected)]
    np.testing.assert_array_equal(address[e], expected)
    opponent = events[e, 2][b]
    mine = t["order"][b, k]

    def next_(v, slot):
        v = np.sort(v)
        pos = (r[b] * 100 + slot) * 1000000 + clock[b]
        return np.minimum(9999, np.r_[v, 10**15][np.searchsorted(v, pos + 1)] - pos)

    s, dst = events[:, 2:4].T
    pairs = (events[:, 0] * 100 + s * 10 + dst) * 1000000 + events[:, 1]
    give = next_(pairs, mine * 10 + opponent)
    take = next_(pairs, opponent * 10 + mine)

    def personal(v, slot):
        return next_((v[:, 0] * 100 + v[:, slot]) * 1000000 + v[:, 1], mine)

    fire = personal(raw[(raw[:, 5] == 2) & (raw[:, 4] == 1) & (raw[:, 2] >= 0)], 2)
    early = np.minimum.reduce([fire, personal(events, 2), personal(events, 3)]) < 64
    dt = np.full_like(r, 9999)
    np.minimum.at(dt, b, give)
    tied = np.bincount(b, weights=(give == dt[b])) > 1
    candidate = (give <= 320) & (give == dt[b]) & ~tied[b]
    side = outcomes(d, t)
    safe = t["dt"][b, k] > 320
    nearest = k == t["h"][b]
    np.testing.assert_array_equal(np.where(give[nearest] <= 320, give[nearest], 9999), t["duel"][:, 0])
    y = dict(
        name=candidate,
        hit=give <= 320,
        exposed=take <= 320,
        late=candidate & ~early,
        alive=candidate & safe,
        durable=candidate & side["hold"][b],
        converted=candidate & side["win"][b],
    )
    return y, give, take, side


def geometry(d, t, b, k):
    now = t["now"][b, k]
    was = t["was"][b, k]
    start = now[:, :3].astype(float)
    wound = t["origin"][b].astype(float)
    eye = start.copy()
    eye[:, 2] += 64 - 18 * now[:, 11]
    anchor = wound.copy()
    anchor[:, 2] += 45
    gap = norm(start - wound)
    n = len(start)
    route = np.zeros((n, 8))
    access = np.zeros((n, 3, 2, 3))
    direct = np.zeros((n, 3), bool)
    shift = start - was[:, :3]
    shift[:, 2] = 0
    shift /= np.maximum(1, norm(shift) / 125)[:, None]
    # Rays from the impact-time helper along noisy reported sectors
    # and their opposites, at three distances. No rival poses as probes.
    angle = np.deg2rad(was[:, 3] + t["sector"][b, k, 1])
    direction = np.c_[np.cos(angle), np.sin(angle), np.zeros(n)]
    q = was[:, :3].astype(float)
    q[:, 2] += 64 - 18 * was[:, 11]
    points = (
        q[:, None, None]
        + direction[:, None, None]
        * np.array([1, -1])[None, :, None, None]
        * np.array([300, 700, 1300])[None, None, :, None]
    )
    for name, a in d.iloc[t["r"][b]].groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        geom = Angles(name, tree)

        def sight(u, v, scene=geom.scene):
            u, v = np.broadcast_arrays(u, v)
            return clear(scene, u.reshape(-1, 3), v.reshape(-1, 3)).reshape(u.shape[:-1])

        step = eye[a, None] + shift[a, None] * np.array([1, -1])[None, :, None]
        ok = sight(eye[a, None], step) & (norm(shift[a])[:, None] > 1)
        moved = np.where(ok[:, :, None], step, eye[a, None])
        pos = np.concatenate([eye[a, None], moved], axis=1)
        direct[a] = sight(pos, anchor[a, None])
        visible = sight(anchor[a, None, None], points[a])
        access[a] = sight(pos[:, :, None, None], points[a, None]) & visible[:, None]
        snap, node = tree.query(start[a])
        snap_w, goal = tree.query(wound[a])
        roots, loc = np.unique(node, return_inverse=True)
        costs = dijkstra(adj, indices=roots, directed=True).astype("f")
        path = costs[loc, goal]
        valid = (snap < 180) & (snap_w < 180) & np.isfinite(path)
        dist = np.where(valid, np.maximum(gap[a], path), gap[a])
        # Approximate nearest reachable sight point among local nav
        # centers, including centers near either end of this route.
        options = np.column_stack([tree.query(start[a], k=24)[1], tree.query(wound[a], k=24)[1]])
        feet = tree.data[options]
        eye_node = feet + [0, 0, 64]
        sees = sight(eye_node, anchor[a, None])
        travel = np.maximum(costs[loc[:, None], options], norm(feet - start[a, None]))
        reach = np.minimum(np.where(sees, travel, np.inf).min(1), dist)
        reach = np.where(valid, np.where(direct[a, 0], 0, reach), gap[a])
        straight = np.minimum(np.where(sees, norm(feet - start[a, None]), np.inf).min(1), gap[a])
        straight = np.where(direct[a, 0], 0, straight)
        route[a] = np.c_[dist, reach, valid, sees.mean(1), snap, straight, sees[:, :24].mean(1), sees[:, 24:].mean(1)]
        del costs, geom
    return gap, route, direct, access


def stratify(d, t, z, y, give, side, p, rows):
    b = z["b"]
    n = len(t["r"])
    gap = z["gap"]
    real = z["new"]
    line = z["line"]
    short = z["reach"] <= 250
    # Same injury, approximate distance controls, closest gap pair.
    roster = np.full((n, 5), -1)
    roster[b, z["k"]] = np.arange(len(b))
    pairs = roster[b]
    x, w = np.where(pairs >= 0)
    u = pairs[x, w]
    delta = abs(gap[x] - gap[u])
    ready = z["ready"][x] == z["ready"][u]
    quiet = z["quiet"]
    common = (delta <= 150) & (gap[x] <= 1400) & (gap[u] <= 1400) & z["valid"][x] & z["valid"][u]
    close = common & ready & quiet[x] & quiet[u]
    ordered = np.lexsort((u, x, delta, b[x]))
    for name, measure, flag in (
        ("line", "walls", common & line[x] & ~line[u]),
        ("distance", "path", common & short[x] & ~short[u]),
        ("blocked", "path", common & short[x] & ~short[u] & ~line[x] & ~line[u]),
        ("quiet", "path", close & short[x] & ~short[u]),
        ("arc", "reach", common & z["arc"][x] & ~z["arc"][u] & z["noise"][u]),
        ("common_gun", "reach", close & z["arc"][x] & ~z["arc"][u] & z["noise"][u]),
    ):
        pick = ordered[flag[ordered]]
        if not len(pick):
            continue
        pick = pick[np.r_[True, np.diff(b[x[pick]]) != 0]]
        a, c = x[pick], u[pick]
        if name == "blocked":
            # Review a true and a false positive on nearly equal gaps.
            for event in (y["name"] & y["alive"], y["exposed"] & ~y["hit"]):
                ids = np.flatnonzero(quiet[a] & z["noise"][a] & z["aligned"][a] & event[a])
                if not len(ids):
                    continue
                pick = ids[p["full"]["name"][a[ids]].argmax()]
                chosen = np.array([a[pick], c[pick]])
                j = b[a[pick]]
                row = d.iloc[t["r"][j]]
                print(
                    "blocked",
                    row.demo,
                    row["round"],
                    t["seconds"][j],
                    "victim",
                    t["j"][j] + 1,
                    "helpers",
                    t["order"][j, z["k"][chosen]] + 1,
                    "gap",
                    gap[chosen],
                    "reach",
                    z["reach"][chosen],
                    "initial",
                    z["sector"][chosen],
                    "turn",
                    z["turn"][chosen],
                    "p",
                    p["full"]["name"][chosen],
                    "hit",
                    give[chosen],
                    "incoming",
                    z["take"][chosen],
                    "won",
                    side["win"][j],
                    "hold",
                    side["hold"][j],
                )
        ci = bootstrap(d, z["r"][a])
        for label in ("name", "late", "exposed", "alive", "durable"):
            v = y[label].astype(float)
            truth = v[a] - v[c]
            for ref in ("none", measure):
                error = truth if ref == "none" else truth - p[ref][label][a] + p[ref][label][c]
                rows.append(
                    dict(
                        scope="matched",
                        split="strict",
                        model=name,
                        reference=ref,
                        label=label,
                        n=len(a),
                        hits=v[a].sum(),
                        other=v[c].sum(),
                        rate=v[a].mean(),
                        conditional=v[c].mean(),
                        avg_gap=gap[a].mean(),
                        peer_gap=gap[c].mean(),
                        **ci(error),
                    )
                )
    for name, m in dict(
        all=b >= 0,
        gun=z["noise"],
        aligned=z["aligned"],
        new=real,
        quiet_new=real & quiet,
        held=z["aligned"] & ~real,
        off=z["noise"] & ~z["aligned"],
    ).items():
        for feature, group in dict(
            all=b >= 0, line=line, within=short & ~line, beyond=~short & ~line, both=z["arc"], no_arc=~z["arc"]
        ).items():
            a = m & group & z["valid"] & (gap <= 1400)
            if a.sum() < 30:
                continue
            h = a & y["name"]
            rows.append(
                dict(
                    scope="observed",
                    split="strict",
                    model=name,
                    reference=feature,
                    label="name",
                    n=a.sum(),
                    hits=h.sum(),
                    rate=h.sum() / a.sum(),
                    pred=p["base"]["name"][a].mean(),
                    median=np.median(give[h]) / 64 if h.any() else np.nan,
                    late=y["late"][a].sum(),
                    exposed=y["exposed"][a].sum(),
                    durable=y["durable"][a].sum(),
                    holds=side["hold"][b[a]].sum(),
                    won=side["win"][b[a]].sum(),
                    avg_gap=gap[a].mean(),
                )
            )

    # Does a short path to a possible line distinguish realignment
    # from holding an existing angle? Contrast within blocked helpers.
    mask = quiet & z["valid"] & (gap <= 1400) & ~line & z["aligned"]
    ids = np.flatnonzero(mask)
    cell = 2 * real[ids].astype(int) + short[ids]
    group = pd.factorize(d.series.iloc[z["r"][ids]])[0]
    ng = group.max() + 1
    weights = np.random.default_rng(16).multinomial(ng, np.full(ng, 1 / ng), size=5000)
    totals = np.bincount(group * 4 + cell, minlength=4 * ng).reshape(ng, 4)
    for label in ("name", "late", "exposed", "alive", "durable"):
        for ref in ("none", "path"):
            value = y[label][ids].astype(float)
            if ref != "none":
                value -= p[ref][label][ids]
            sums = np.bincount(group * 4 + cell, value, minlength=4 * ng).reshape(ng, 4)
            observed = sums.sum(0) / totals.sum(0)
            replicates = (weights @ sums) / (weights @ totals)
            for groupname, contrast in (
                ("new", [0, 0, -1, 1]),
                ("held", [-1, 1, 0, 0]),
                ("interaction", [1, -1, -1, 1]),
            ):
                lo, hi = np.quantile(replicates @ contrast, [0.025, 0.975])
                rows.append(
                    dict(
                        scope="moderation",
                        split="strict",
                        label=label,
                        model=groupname,
                        reference=ref,
                        n=totals[:, np.array(contrast) != 0].sum(),
                        gain=observed @ contrast,
                        low=lo,
                        high=hi,
                        series=ng,
                    )
                )


def design(t, b, k, gap, route, direct, access):
    # b maps candidates to injury rows. k is a friendly relative slot.
    n = len(t["r"])
    idx = np.arange(len(k))

    def rank(v):
        p = np.full((n, 5), np.inf)
        p[b, k] = v
        return (p[b] < v[:, None]).sum(1)

    def pool(v):
        grouped = np.zeros((n, v.shape[1]))
        np.add.at(grouped, b, v)
        return grouped[b] - v

    def distance(v):
        return np.c_[
            np.log1p(v) / 7, np.exp(-v / 250), np.exp(-v / 800), v < 300, v < 600, v < 1000, rank(v) / 4, rank(v) == 0
        ]

    live = t["live"][:, :5]
    now = t["now"][b, k]
    was = t["was"][b, k]
    old = t["old"][b, k]
    v = t["j"] % 5
    own = now[:, 5] / 100
    clock = t["seconds"][b] / 100
    screen = t["sight"][b, :, k]
    act = t["active"][b, k]
    activity = np.c_[
        act[:, 0],
        act[:, 1],
        act[:, 3],
        screen[:, :3].any(1),
        screen[:, 3:].any(1),
        now[:, 14] > 0,
        own,
        (now[:, 8] > 0) & (now[:, 9] == 0),
    ]
    state = np.c_[
        np.ones(len(b)),
        clock,
        t["j"][b] < 5,
        t["count"][b],
        live[b].sum(1),
        t["present"][b],
        t["fatal"][b],
        t["dmg"][b] / 100,
        t["now"][b, v[b], 5] / 100,
        now[:, 7] / 5000,
        now[:, 6] / 100,
        now[:, 10],
        activity,
        pool(activity) / 3,
    ]
    dv = now[:, :3] - was[:, :3]
    origin = t["origin"][b]
    aim = np.degrees(np.arctan2(origin[:, 1] - now[:, 1], origin[:, 0] - now[:, 0]))
    projection = norm(now[:, :3] + dv - origin)
    prior = t["dist"][b, k]
    step = t["heard"][b, k, 0]
    noise = t["heard"][b, k, 1]
    sector = t["sector"][b, k, 1]
    delta = wrap(now[:, 3] - was[:, 3])
    post = cosine(sector - delta)
    initial = cosine(sector)
    aligned = noise & (post > 0.7)
    new = aligned & (initial <= 0.7)
    quiet = ~(act[:, 0] | act[:, 3] | screen[:, 3:].any(1))
    activity_cue = np.c_[
        noise,
        step,
        initial * noise,
        post * noise,
        aligned,
        new,
        cosine(t["sector"][b, k, 0] - delta) * step,
        t["signal"][b, k, 4:, 4:].sum(1),
    ]
    movement = np.c_[
        norm(dv) / 125,
        norm(was[:, :3] - old[:, :3]) / 125,
        (gap - prior) / 125,
        (projection - gap) / 125,
        cosine(delta),
        cosine(aim - now[:, 3]),
        abs(dv[:, 2]) / 125,
        now[:, 11],
        norm(dv) < 20,
    ]
    D, R, ok, coverage, error, free, local, far = route.T
    line = direct[:, 0]
    terrain = np.c_[line, gap < 300, abs(origin[:, 2] - now[:, 2]) / 300, ok, error.clip(max=200) / 100]

    def interaction(c):
        return np.c_[c, c * aligned, c * new, c * act[:, 0], c * quiet, c * np.exp(-gap / 600)]

    def fan(m, phase=0):
        clear = access[:, phase, m].astype(float) * noise[:, None]
        return np.c_[clear, interaction(clear.mean(1)), (clear.sum(1) > 0) & aligned]

    def ahead(phase):
        return np.c_[direct[:, phase], (direct[:, phase] & ~line), fan(0, phase)]

    block = dict(
        state=state,
        euclid=np.c_[distance(gap), distance(prior), distance(projection)],
        motion=movement,
        cue=np.c_[activity_cue, pool(activity_cue) / 3],
        terrain=terrain,
        wall=interaction(line),
        path=np.c_[distance(D), interaction(np.exp(-D / 600))],
        reach=np.c_[distance(R), coverage, interaction(np.exp(-R / 600))],
        patch=np.c_[coverage, local, far],
        straight=np.c_[distance(free), interaction(np.exp(-free / 600))],
        arc=fan(0),
        opposite=fan(1),
        forward=ahead(1),
        reverse=ahead(2),
    )
    # Rotate only tactical features among teammates as a negative control.
    roster = np.full((n, 5), -1)
    roster[b, k] = idx
    options = roster[b[:, None], (k[:, None] + np.arange(1, 6)) % 5]
    swap = options[idx, (options >= 0).argmax(1)]
    block["swap"] = np.c_[block["reach"][swap], block["arc"][swap]]
    block["alt"] = block["reach"][swap]
    base = "state euclid motion cue"
    walls = base + " terrain wall"
    path = walls + " path"
    reach = path + " reach"
    full = reach + " arc"
    forms = dict(
        distance="state euclid",
        base=base,
        walls=walls,
        path=path,
        patch=path + " patch",
        free=path + " patch straight",
        enriched=reach + " patch",
        reach=reach,
        alt=path + " alt",
        full=full,
        back=reach + " opposite",
        swap=path + " swap",
        forward=full + " forward",
        reverse=full + " reverse",
    )
    x, f = matrix(block, forms)
    x[:, 1:] /= 1.5
    z = dict(
        b=b,
        k=k,
        r=t["r"][b],
        clock=t["clock"][b],
        gap=gap,
        route=D,
        reach=R,
        valid=ok.astype(bool),
        line=line,
        new=new,
        quiet=quiet,
        aligned=aligned,
        noise=noise,
        sector=sector,
        turn=delta,
        arc=(access[:, 0, 0].sum(1) > 0) & noise,
        rank=rank(gap),
        rank_d=rank(D),
        rank_r=rank(R),
    )
    z.update(cover=coverage, prior=prior, ready=activity[:, -1].astype(bool), activate=act[:, 0])
    return x, f, z


def score(d, t, z, y, give, side, p, split, rows):
    b = z["b"]
    n = len(t["r"])

    def sum_by(v):
        return np.bincount(b, v, minlength=n)

    ci = bootstrap(d, t["r"])
    for label, truth in y.items():
        loss = {m: sum_by((v[label] - truth) ** 2) for m, v in p.items()}
        for m, v in p.items():
            if label not in ("name", "late", "durable") and m not in ("base", "path", "reach", "full", "forward"):
                continue
            ref = dict(
                base="distance",
                walls="base",
                path="walls",
                reach="path",
                full="reach",
                forward="full",
                patch="path",
                free="patch",
                enriched="free",
            ).get(m, "full")
            rows.append(
                dict(
                    scope="score",
                    split=split,
                    label=label,
                    model=m,
                    reference=ref,
                    n=n,
                    hits=truth.sum(),
                    rate=truth.sum() / n,
                    pred=v[label].sum() / n,
                    loss=loss[m].mean(),
                    **ci(loss[ref] - loss[m]),
                )
            )

    # Rank exactly one candidate even with no response.
    def top(q):
        order = np.lexsort((z["k"], -q, b))
        result = order[np.r_[True, np.diff(b[order]) != 0]]
        np.testing.assert_array_equal(b[result], np.arange(n))
        return result

    if split == "strict":
        stratify(d, t, z, y, give, side, p, rows)
    methods = {name: top(v["name"]) for name, v in p.items()}
    methods.update(euclidean=top(-z["gap"]), navigation=top(-z["route"]), initial=top(-t["dist"][b, z["k"]]))
    for label in ("name", "late", "durable", "alive"):
        loss = {m: sum_by((v[label] - y[label]) ** 2) for m, v in p.items()}
        for m, ref in (
            ("full", "base"),
            ("reach", "alt"),
            ("full", "swap"),
            ("forward", "reverse"),
            ("full", "back"),
            ("reach", "patch"),
        ):
            rows.append(
                dict(
                    scope="contrast",
                    split=split,
                    label=label,
                    model=m,
                    reference=ref,
                    n=n,
                    loss=loss[m].mean(),
                    **ci(loss[ref] - loss[m]),
                )
            )
    for name, a in methods.items():
        correct = y["name"][a].astype(float)
        future = sum_by(y["name"]) > 0
        rows.append(
            dict(
                scope="top",
                split=split,
                label="name",
                model=name,
                reference="base",
                n=n,
                hits=correct.sum(),
                rate=correct.mean(),
                conditional=correct[future].mean(),
                **ci(correct - y["name"][methods["base"]]),
            )
        )
    for model in ("base", "full", "forward"):
        if split != "strict" and model != "forward":
            continue
        for label, thresholds in dict(name=(0.25, 0.4), late=(0.10, 0.15), durable=(0.12, 0.2)).items():
            q = p[model][label]
            for cut in thresholds:
                a = first(z["r"], z["clock"], q, q >= cut)
                if len(a) < 20:
                    continue
                correct = a[y[label][a]]
                stats = bootstrap(d, z["r"][a])(y[label][a].astype(float))
                rows.append(
                    dict(
                        scope="first",
                        split=split,
                        label=label,
                        model=model,
                        n=len(a),
                        cut=cut,
                        hits=len(correct),
                        rate=stats["gain"],
                        low=stats["low"],
                        high=stats["high"],
                        pred=q[a].mean(),
                        median=np.median(give[correct]) / 64 if len(correct) else np.nan,
                        late=y["late"][a].sum(),
                        holds=side["hold"][b[a]].sum(),
                        won=side["win"][b[a]].sum(),
                        other=y[label][methods["euclidean"][b[a]]].sum(),
                    )
                )
                if split == "strict" and model == "forward" and label == "late" and cut == 0.10:
                    for mask in (y["late"] & side["win"][b], ~y["hit"] & y["exposed"]):
                        ids = a[mask[a] & z["new"][a]]
                        if not len(ids):
                            continue
                        i = ids[q[ids].argmax()]
                        row = d.iloc[z["r"][i]]
                        j = b[i]
                        print(
                            row.demo,
                            row["round"],
                            t["seconds"][j],
                            "victim/helper",
                            t["j"][j] + 1,
                            t["order"][j, z["k"][i]] + 1,
                            "p",
                            q[i],
                            "gap/path/reach",
                            z["gap"][i],
                            z["route"][i],
                            z["reach"][i],
                            "initial,turn",
                            z["sector"][i],
                            z["turn"][i],
                            "hit",
                            give[i],
                            "net",
                            t["net"][j],
                            "incoming",
                            z["take"][i],
                            "win",
                            side["win"][j],
                            "hold",
                            side["hold"][j],
                            "quiet",
                            z["quiet"][i],
                        )


def main():
    d = development()[0]
    t = assemble(d)
    b, k = np.where(t["ally"])
    y, give, take, side = labels(d, t, b, k)
    gap, route, direct, access = geometry(d, t, b, k)
    x, f, z = design(t, b, k, gap, route, direct, access)
    z["take"] = take
    print("eligible", len(b), {key: int(v.sum()) for key, v in y.items()}, route.mean(0), direct.mean(0), access.mean())
    rows = []
    for split, p in forecast(d, z, x, f, y):
        score(d, t, z, y, give, side, p, split, rows)
    pd.DataFrame(rows).to_csv(OUT / "cerussiteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
