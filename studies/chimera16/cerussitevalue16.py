"""Cerussite. Can backup reach a threatened player before the nearest rival?

Primary test: Route versus reproduced Lazulite Blend on later decisions,
equal weight per round. All 9,020 development clocks after a gun kill,
spectator settings. Keep postplant unchanged. Only current and earlier
positions enter the predictors. On each map, match the two most recent
half-second endpoints to nav-mesh cells. Use directed shortest center
distances, falling back to straight 3-D distance where unreachable or
more than 180 units off node. Apply a bounded half-second displacement
projected down the route, so crossing a mesh seam cannot imply a sprint.
Estimate how quickly a living rival can reach a player's pocket versus
a teammate reaching that player or intercepting the same rival. Discount
support from injured or unready players. These are accessibility proxies,
not predictions of an observed route or the first time a player can shoot.

Auxiliary targets on every preplant read: signed late first kill (T +1,
CT -1) where that killer survives through three seconds or earlier round
end. Unique first opposing gun death must be +32 through +192 inclusive.
Absent, tied and earlier outcomes score zero. Early uses +1 through +31.
Also measure signed net deaths CT minus T, and direct win. Training-only
ridge residualize both outcomes and extra features relative to roster,
access, coarse proximity, current and projected aim and simultaneous
coverage. Fit the association of the auxiliary target with win after
this adjustment. Price only the contribution of the added forecast in
each held group on top of Blend. No held forecast is used for training.

Line uses straight distances. Frozen uses unprojected routes. Reverse
uses reverse arc direction. Wrong rotates each player's assigned helper
support over their living teammates. Solo removes support. Quick,
Net and Direct change the priced training target. Price changes are
bounded to legal probabilities. Win means T round Brier. Signed auxiliary
scores are mean squared errors. Overlapping development splits only.
Paired series bootstrap conditions on fixed forecasts.

Exploratory after initial results: average the Wrong control over possible
live assignments (Other), or all living slots (Mean). Compare conditional
helper ranks for actual gun trades: unique opposing gun kill, then within
96 ticks and by tick 192 another opponent kills the shooter and survives
that tick. Require two or more live teammates of the opening victim at
the read. All ranks use read-time information plus the actual kill pair
identity, so these are retrospective diagnostics, never live alerts.
Late means that the return comes at least one second after the read.
Credit tied top ranks evenly. Report accuracy and paired series intervals.
Minimum path to killer or victim, distance to killer alone (Attack), to
victim alone (Guard), and estimated projected sight to killer (Aim).
Separate Calls use no outcome to assign the trio or choose reads. Select
the directed pair with peak forecast aim weighted by return angle and
range, then rank its potential helper from the read. One call per read
with at least two possible teammates for some eligible opposing target.
Report full-trio hits per call with all non-trades counted as misses.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from garnetcue16 import stats
from lazulitevalue16 import (
    OUT,
    SPLIT,
    damage,
    danger,
    development,
    expit,
    features,
    intercept,
    labels,
    lanes,
    lanescores,
    overlap,
    prepare,
    probe,
    report,
    rounds,
    run,
    saved,
    scale,
    targets,
)
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra


def routing(fr, data):
    now, prev, live, c4, *_ = data
    pos = np.stack([prev[:, :, :3], now[:, :, :3]], axis=1)
    line = np.linalg.norm(pos[:, :, :, None] - pos[:, :, None, :], axis=-1)
    paths = line.copy()
    n = len(now)
    slot = np.arange(10)
    opponent = slot[:, None] // 5 != slot // 5
    valid = live[:, :, None] & live[:, None, :] & opponent
    trusted = np.zeros_like(line, dtype=bool)
    for m, idx in fr.groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy" / "navs" / f"de_{m}.json")
        err, node = tree.query(pos[idx])
        nodes, lookup = np.unique(node, return_inverse=True)
        cost = dijkstra(adj, directed=True, indices=nodes).astype("f")
        reach = cost[lookup.reshape(node.shape)[:, :, :, None], node[:, :, None, :]]
        ok = err < 180
        known = ok[:, :, :, None] & ok[:, :, None, :] & np.isfinite(reach)
        trusted[idx] = known
        paths[idx] = np.where(known, np.maximum(reach, line[idx]), line[idx])
        del cost
    print(
        "trusted",
        trusted[:, 1][valid].mean(),
        "detour over 300",
        ((paths[:, 1] - line[:, 1]) > 300)[valid].mean(),
        flush=True,
    )
    step = np.linalg.norm(pos[:, 1] - pos[:, 0], axis=2).clip(max=125)
    maxshift = step[:, :, None] + step[:, None, :]

    def project(cost):
        change = (cost[:, 1] - cost[:, 0]).clip(-maxshift, maxshift)
        return (cost[:, 1] + change).clip(0)

    route = project(paths)
    peer = rotate(live)
    row = np.arange(n)[:, None]
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0) & (now[:, :, 14] <= 0)
    power = (0.55 + 0.45 * ready) * (0.60 + 0.40 * now[:, :, 5] / 100)
    ally = (~opponent) & (slot[:, None] != slot) & live[:, :, None] & live[:, None, :]
    count = live.reshape(n, 2, 5).sum(2)

    def terms(metric, mode):
        # row i is threatened, column k the source moving toward i.
        incoming = np.where(valid, metric.swapaxes(1, 2), 99999)
        enemy = incoming.argmin(2)
        danger = incoming.min(2)
        reach = np.exp(-danger / 680) * live
        rival = power[row, enemy]
        via = metric[np.arange(n)[:, None, None], slot[None, None, :], enemy[:, :, None]]
        arrive = np.minimum(metric.swapaxes(1, 2), via)
        help_time = arrive + 300 * (1 - power[:, None, :])
        best = np.where(ally, help_time, 99999).min(2)
        if mode == "wrong":
            best = best[row, peer]
        if mode == "solo":
            best = np.full_like(best, 99999)
        unavailable = expit((best - danger + 100) / 170)
        if mode in ("other", "mean"):
            possible = (slot[:, None] // 5 == slot // 5) & live[:, None, :]
            if mode == "other":
                possible = possible & (slot[:, None] != slot)
            trial = expit((best[:, None, :] - danger[:, :, None] + 100) / 170)
            unavailable = np.where(possible.any(2), (possible * trial).sum(2) / possible.sum(2).clip(1), unavailable)
        unsupported = reach * unavailable
        joint = reach - unsupported

        def pool(a):
            b = a.reshape(n, 2, 5)
            return np.c_[b.max(2), b.sum(2) / count]

        return np.c_[
            pool(reach),
            pool(unsupported),
            pool(unsupported * rival * (1.3 - 0.6 * power)),
            pool(joint),
            (unsupported * c4).sum(1),
        ]

    return (line[:, 1], project(line), paths[:, 1], route), {
        k: terms(a, k)
        for k, a in [
            ("route", route),
            ("other", route),
            ("mean", route),
            ("line", project(line)),
            ("frozen", paths[:, 1]),
            ("reverse", route.swapaxes(1, 2)),
            ("wrong", route),
            ("solo", route),
        ]
    }


def auxiliary(z, u, s, prepared, coarse, blocks, extra, labels, y, ref):
    *_, p, post = prepared
    g = p["aim"][:, :7]
    x = np.c_[
        p["material"],
        p["access"],
        p["dynamic"][:, 7:],
        g,
        g * p["first"][:, None],
        coarse,
        blocks["screen"],
        blocks["split"],
    ]
    names = list(extra)
    all_terms = np.column_stack(list(extra.values()))
    changes = {k: np.zeros(len(u)) for k in [*names, "quick", "net", "direct"]}
    laws = {k: np.full_like(labels, np.nan) for k in [*names, "base"]}
    for tr, te in zip(*z[s], strict=True):
        t = tr[u] & ~post
        v = te[u] & ~post
        q = intercept(scale(x, t))
        a = scale(all_terms, t)
        proj = q[t]
        rhs = np.c_[labels[t], y[t], a[t]]
        ridge = np.eye(q.shape[1]) * 150
        ridge[0, 0] = 0
        beta = np.linalg.solve(proj.T @ proj + ridge, proj.T @ rhs)
        err = rhs - proj @ beta
        base = q[v] @ beta
        laws["base"][v] = base[:, :3]
        slope = (err[:, :3].T @ err[:, 3]) / ((err[:, :3] ** 2).sum(0) + 100)
        for k, sub in zip(names, np.array_split(np.arange(a.shape[1]), len(names)), strict=True):
            raw = err[:, 4 + sub]
            wt = np.linalg.solve(raw.T @ raw + 350 * np.eye(len(sub)), raw.T @ err[:, :4])
            delta = (a[v][:, sub] - base[:, 4 + sub]) @ wt
            laws[k][v] = base[:, :3] + delta[:, :3]
            changes[k][v] = delta[:, 0] * slope[0]
            if k == "route":
                changes["quick"][v] = delta[:, 1] * slope[1]
                changes["net"][v] = delta[:, 2] * slope[2]
                changes["direct"][v] = delta[:, 3]
    return {k: (ref + b).clip(0, 1) for k, b in changes.items()}, laws


def audit(z, u, fr, stage, lag, shooter, data, matrices, rows):
    from benitoiterays16 import RAYS, TIMES

    n = len(u)
    idx = np.arange(n)
    source = z["killer"][u]
    dead = z["dead"][u]
    i = shooter.clip(max=9)
    j = np.where(source < 10, dead, 999).argmin(1)
    k = source[idx, i]
    tick = dead[idx, i]
    eligible = data[2] & (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    trade = (stage > 2) & (k < 10) & (k != j) & (tick > lag) & (tick <= lag + 96) & (dead[idx, k.clip(max=9)] > tick)
    assert eligible[idx[trade], k[trade]].all()
    usable = trade & (eligible.sum(1) >= 2)
    line, step, static, path = matrices

    def gap(d):
        return np.minimum(d[idx, :, i], d[idx, :, j])

    scores = dict(
        route=gap(path),
        line=gap(line),
        step=gap(step),
        frozen=gap(static),
        attack=path[idx, :, i],
        guard=path[idx, :, j],
    )
    with np.load(RAYS) as f:
        q = f["rays"][u].astype("f")
    q[:, 1] = q[:, 1].swapaxes(1, 2).copy()
    q = q[idx[:, None], z["order"][u, ::5] // 5]
    focus = (q[..., 0] * (1 - q[..., 1]) * (0.2 + 0.8 * q[..., 2]) / (1 + np.asarray(TIMES) / 40)).max(-1)
    true = np.zeros((n, 10, 10))
    true[:, :5, 5:] = focus[:, 0]
    true[:, 5:, :5] = focus[:, 1]
    optic = true[idx, :, i]
    scores.update(aim=-optic - 0.1 * np.exp(-gap(line) / 600), joint=-optic - 0.1 * np.exp(-gap(path) / 600))
    # Unconditional projection. Every candidate shooter and target is live.
    live = data[2]
    count = live.reshape(n, 2, 5).sum(2)
    slot = np.arange(10)
    pairs = live[:, :, None] & live[:, None, :] & (slot[:, None] // 5 != slot // 5) & (count[:, None, slot // 5] >= 3)
    score = (0.12 + true) * np.exp(-line / 1200) / (1 + 2 * true.swapaxes(1, 2))
    pi, pj = np.divmod(np.where(pairs, score, -1).reshape(n, -1).argmax(1), 10)
    possible = live & (slot // 5 == pj[:, None] // 5) & (slot != pj[:, None])
    available = pairs.any((1, 2))
    correct = (pi == i) & (pj == j) & trade
    estimates = {}
    for name, cost in [("route", path), ("line", line)]:
        gap2 = np.minimum(cost[idx, :, pi], cost[idx, :, pj])
        top = possible & (gap2 == np.where(possible, gap2, np.inf).min(1, keepdims=True))
        estimates[name] = correct * top[idx, k.clip(max=9)] / top.sum(1).clip(1)
    estimates["chance"] = correct / possible.sum(1).clip(1)
    print("calls", available.sum(), correct[available].sum(), flush=True)
    for name, subset in [("calls", available), ("calls_late", available)]:
        lead = (tick >= 64) if name == "calls_late" else np.ones(n, bool)
        for ref in ["chance", "line"]:
            a = (estimates["route"] * lead)[subset]
            b = (estimates[ref] * lead)[subset]
            rows.append(
                dict(
                    split="fixed",
                    scope=name,
                    model="route",
                    ref=ref,
                    n=subset.sum(),
                    score=a.mean(),
                    base=b.mean(),
                    gain=(a - b).mean(),
                    **stats(fr[subset], a - b),
                )
            )
    accuracy = {}
    for key, a in scores.items():
        best = (a == np.where(eligible, a, np.inf).min(1, keepdims=True)) & eligible
        accuracy[key] = best[idx, k.clip(max=9)] / best.sum(1).clip(1)
    accuracy["chance"] = 1 / eligible.sum(1).clip(1)
    print("strict return counts", trade.sum(), usable.sum(), flush=True)
    for kind, sel in [("helper", usable), ("late_helper", usable & (tick >= 64)), ("late_open", usable & (lag >= 32))]:
        for key, ref in [("route", k) for k in accuracy if k != "route"] + [("joint", "aim"), ("attack", "line")]:
            g = accuracy[key][sel] - accuracy[ref][sel]
            rows.append(
                dict(
                    split="conditional",
                    scope=kind,
                    model=key,
                    ref=ref,
                    n=sel.sum(),
                    score=accuracy[key][sel].mean(),
                    base=accuracy[ref][sel].mean(),
                    gain=g.mean(),
                    **stats(fr[sel], g),
                )
            )


def main():
    z = saved()
    d, h = development()[:2]
    _, u = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    assert len(u) == 9020
    prepared = prepare(z, d, h, u)
    fr = z["frame"].iloc[u]
    y = fr.win.to_numpy(float)
    first = prepared[4]["first"]
    post = prepared[-1]
    data = probe(z, u, post)
    paths = lanes(data, features(data))["live"]
    plant, other, _ = targets(z, u, data, post, d)
    coarse = danger(z, u, data)["coarse"]
    blocks = overlap(z, u, data)
    blocks.update(lanescores(z, u, data))
    stage, lag, shooter = labels(z, u)
    net = damage(z, u, data[0])
    groups = dict(first=first, all=np.ones(len(u), bool), later=~first)
    rows = []
    r = z["r"][u]
    print("sizes", len(u), first.sum(), (~first & ~post).sum(), (net[:, 1] != 0).sum(), flush=True)
    matrices, extra = routing(fr, data)
    audit(z, u, fr, stage, lag, shooter, data, matrices, rows)
    direction = np.where(stage == 1, 1.0, np.where(stage == 2, -1.0, 0.0))
    signed = np.c_[direction * (lag >= 32), direction * (lag < 32), net[:, 0]]
    print("events", np.sum(abs(signed[~post]), axis=0), flush=True)
    for s in SPLIT:
        p, _ = run(z, d, u, s, prepared, paths, plant, other, coarse, blocks, stage, net)
        if s == "strict":
            assert abs(((y[~first] - p["blend"][~first]) ** 2).mean() - 0.1150159) < 1.0e-7
        out, law = auxiliary(z, u, s, prepared, coarse, blocks, extra, signed, y, p["blend"])
        p.update(out)
        for tag, mask in groups.items():
            if tag != "all":
                print(
                    s,
                    tag,
                    {key: round(float(((p[key][mask] - y[mask]) ** 2).mean()), 8) for key in ["blend", *out]},
                    flush=True,
                )
            pairs = [
                ("route", k)
                for k in (
                    "blend",
                    "arrival",
                    "split",
                    "direction",
                    "line",
                    "reverse",
                    "frozen",
                    "wrong",
                    "solo",
                    "quick",
                    "net",
                    "direct",
                )
            ]
            pairs.extend((k, "blend") for k in ("line", "net", "quick", "direct", "mean", "other", "wrong"))
            for key, ref in pairs:
                report(rows, s, tag, mask, key, ref, p, y, fr)
                if tag != "first":
                    rounds(rows, s, mask, "round_" + tag, p, key, ref, y, fr, r)
            if tag == "all":
                continue
            for j, kind in enumerate(["late", "early", "loss"]):
                measures = {k: b[:, j] for k, b in law.items()}
                for ref in ("base", "line", "frozen", "wrong", "solo"):
                    report(rows, s, kind + "_" + tag, mask & ~post, "route", ref, measures, signed[:, j], fr)
        if s == "strict":
            for sign in (1, -1):
                k = np.argmax(
                    np.where(~first & ~post & (lag >= 32) & (stage > 0), sign * (p["route"] - p["blend"]), -1)
                )
                print(
                    fr.iloc[k][["series", "demo", "round"]].to_dict(),
                    z["tick"][u[k]],
                    lag[k],
                    shooter[k],
                    stage[k],
                    y[k],
                    net[k],
                    {j: round(float(p[j][k]), 5) for j in ["line", "route", "blend"]},
                    {j: np.round(law[j][k], 4).tolist() for j in ["base", "route"]},
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "cerussitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
