"""Cobaltite. Who could still reach the carrier's lane after the first exchange?

Development spectator forecasts on qualifying preplant reads 32 ticks
after a firearm kill. Require a living known T carrier in kill inventory,
still alive at this read, with no intervening recorded release. No fresh
inventory is assumed. Keep even reads without a subsequent engagement.

Compare the two shortest directed approaches from that player to the
approximate radar site footprints. At five points on each route, compare
each ready or impaired teammate's time of arrival to the carrier's
projected arrival, and do the same for CTs. Nominal speed 225 units/s,
plant 3.2s. Include the prior half second motion. Routes and apparent
synchrony are potential, not observed intent, knowledge or causality.
Use Euclidean distance on missing navigation links.

Fit two conditional logistic forecasts in each legal fold for each of
eventual T win and plant. Both know generic casualty team, timing,
resources, carrier and site pressure. Convoy adds transit coordination
and the lost player's role relative to the two routes. At inference
integrate all 30 possible first opposing gun victim and time scenarios,
plus none/tie, using the existing held Apatite Cross three-second law.
The bins cover ticks 1..31, 32..63 and 64..192. Counterfactual access
discounts an actor if a hypothetical loss precedes carrier arrival.
Shift Sequence win odds by half the estimated change. All observed
losses enter only training/evaluation. No training on held predictions.

Primary win Brier: Convoy vs Sequence on carrier reads equally weighting
rounds. Direct omits first-kill conditions in both fits. Routes adds
transit but no named loss. Wrong cycles victim probabilities across live
teammates. Invert reverses timing bins within victim. Blank uses held
probabilities from a forecast without projected cover. Each win change
uses the same scenario weights for its own generic comparator. Static
omits the motion adjustment to Routes. Flip swaps the CT approach
estimates for the two destinations in Routes. Series intervals
fix forecasts. Multiple clocks can describe one fight; refits overlap.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from gapradar16 import sites
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from zunyitevalue16 import (
    OUT,
    SPLIT,
    danger,
    development,
    expit,
    features,
    fit,
    intercept,
    labels,
    lanes,
    lanescores,
    load,
    prepare,
    probe,
    report,
    rounds,
    run,
    saved,
    scale,
    stages,
    targets,
)


def eligible(z, u, data, post):
    fr = z["frame"].iloc[u]
    take = ~post & (data[3].sum(1) == 1)
    before = take.sum()
    for (series, demo), idx in fr.groupby(["series", "demo"]).indices.items():
        events = np.load(OUT / "forkdrops_local" / f"{series}_{demo}.npy")[:, :2]
        ticks = np.rint(z["time"][u[idx]] * 64).astype(int)
        dt = ticks[:, None] - events[None, :, 1]
        same = fr["round"].to_numpy()[idx, None] == events[None, :, 0]
        take[idx] &= ~((dt >= 0) & (dt < 32) & same).any(1)
    print("held-at-kill, current candidates", before, take.sum(), flush=True)
    return np.flatnonzero(take)


def transit(z, u, data, r):
    us = u[r]
    pick = data[3][r].argmax(1)
    home = data[0][r, pick, :3]
    assert (pick < 5).all()
    x, old, live = (field[r] for field in data[:3])
    n = len(r)
    path = np.zeros((n, 2, 5, 3))
    steps = np.zeros((n, 2, 5))
    dist = np.zeros((n, 2, 5, 10))
    good = np.zeros((n, 2), bool)
    folder = Path.home() / ".awpy"
    meta = json.loads((folder / "maps/map-data.json").read_text())
    for arena, ix in z["frame"].iloc[us].groupby("map").indices.items():
        tree, adj = graph(folder / "navs" / f"de_{arena}.json")
        off, drop = tree.query(home[ix])
        error, player = tree.query(x[ix, :, :3])
        for site, ends in enumerate(sites(arena, tree.data, meta["de_" + arena])):
            gap, via, _ = dijkstra(adj.T, indices=ends, min_only=True, return_predecessors=True)
            dest = ends[cKDTree(tree.data[ends]).query(home[ix])[1]]
            hops = []
            for j, node in enumerate(drop):
                trusted = off[j] < 180 and np.isfinite(gap[node])
                if trusted:
                    chain = [node]
                    while via[chain[-1]] >= 0:
                        chain.append(via[chain[-1]])
                    assert chain[-1] in ends
                    walk = gap[node] - gap[chain]
                    ids = np.abs(walk[:, None] - np.linspace(0, gap[node], 5)).argmin(0)
                    lane = np.array(chain)[ids]
                    good[ix[j], site] = True
                else:
                    ideal = np.linspace(home[ix[j]], tree.data[dest[j]], 5)
                    lane = tree.query(ideal)[1]
                hops.append(lane)
                a = ix[j]
                path[a, site] = tree.data[lane]
                path[a, site, 0] = home[a]
                direct = np.linalg.norm(path[a, site] - home[a], axis=1)
                steps[a, site] = np.maximum.accumulate(np.maximum(walk[ids], direct) if trusted else direct)
            nodes, inv = np.unique(np.array(hops), return_inverse=True)
            table = dijkstra(adj.T, indices=nodes)
            values = table[inv.reshape(len(ix), 5)[:, :, None], player[:, None, :]]
            dist[ix, site] = np.where(
                np.isfinite(values) & (error[:, None, :] < 180) & (off[:, None, None] < 180), values, 0
            )
    line = np.linalg.norm(path[:, :, :, None] - x[:, None, None, :, :3], axis=4)
    dist = np.maximum(dist, line)

    progress = (np.linalg.norm(path[:, :, :, None] - old[:, None, None, :, :3], axis=4) - line).clip(-125, 125)
    print("routed both sites", good.all(1).sum(), flush=True)

    # Role weights for survivor i on site s and checkpoint k.
    key = np.arange(n)

    def squad(progress, swapped=False):
        eta = np.maximum(0, dist - 0.75 * progress) / 225
        walk = np.maximum.accumulate(np.maximum(0, steps - 0.75 * progress[key, :, :, pick]) / 225, axis=2)
        left = 115 - z["time"][us]
        slack = left[:, None] - walk[:, :, 4] - 3.2
        ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
        force = (0.5 + 0.5 * ready) * (0.5 + 0.5 * x[:, :, 5] / 100) * live
        force[key, pick] = 0
        pressure = force[:, None, None, :] * expit((walk[:, :, :, None] + 0.25 - eta) / 1.25)
        if swapped:
            pressure[:, :, :, 5:] = pressure[:, ::-1, :, 5:].copy()
        escort = pressure[:, :, :, :5].sum(3)
        ct = pressure[:, :, :, 5:].sum(3)
        denial = ct - escort
        grade = expit(slack / 2) * np.exp(-walk[:, :, 4] / 6) * expit(-denial.max(2))
        weight = (grade + 0.001) / (grade.sum(1, keepdims=True) + 0.002)

        def avg(a):
            return (weight * a).sum(1)

        cost = walk[:, :, 4]
        route = np.c_[
            grade.max(1),
            grade.min(1),
            avg(cost),
            avg(escort[:, :, 4]),
            avg(ct[:, :, 4]),
            avg(denial.max(2)),
            avg(denial.mean(2)),
            avg(ct.max(2)),
            avg(escort.min(2)),
            np.tanh(slack.max(1) / 6),
            avg(expit(-slack / 2)),
            avg(denial[:, :, 4]),
        ]
        rank = pick[:, None] == np.arange(10)
        schedule = np.array([0.25, 0.75, 2.0])
        # Coverage lost when a potential victim is no longer available.
        later = expit((walk[:, :, :, None] - schedule) / 0.5)
        loss = pressure[:, :, :, :, None] * later[:, :, :, None, :]
        net = (weight[:, :, None, None] * loss.max(2)).sum(1)
        last = (weight[:, :, None, None] * loss[:, :, 4]).sum(1)
        active = (weight[:, :, None] * later[:, :, 4]).sum(1)
        carry = rank[:, :, None] * np.ones(3)
        hp = x[:, :, 5] / 100
        near = expit((1.5 - eta[:, 0, 0]) / 1.0) * live
        close = near.copy()
        close[key, pick] = 0
        backup = close[:, :5].max(1)
        dropped = carry * active[:, None]

        def repeat(v):
            return np.broadcast_to(v[:, :, None], net.shape)

        role = np.stack(
            [carry, dropped, dropped * (1 - backup[:, None, None]), net, last, repeat(near), repeat(hp), repeat(ready)],
            3,
        )
        role *= np.where(np.arange(10) < 5, -1.0, 1.0)[None, :, None, None]

        return route, role, slack

    route, role, slack = squad(progress)
    return route, role, slack, pick, dict(static=squad(progress * 0)[0], flip=squad(progress, True)[0])


def forecast(s, key, z, u, post, b, ix):
    val = load(f"apatitenet-{s}-{key}", u[~post])["pred"].astype(float) / 65535
    p = np.zeros((len(ix), 10, 3))
    edge = np.zeros((*b["possible"].shape, 3))
    edge[b["possible"]] = np.c_[val[:, -1], (val[:, 0] - val[:, -1] - val[:, 3]).clip(0), val[:, 3]]
    p[:] = edge[ix].reshape(-1, 2, 5, 5, 3).sum(2)[:, ::-1].reshape(len(ix), 10, 3)
    mass = p.sum((1, 2))
    assert mass.max() < 1.002
    p /= mass[:, None, None].clip(1)
    return p


def test(z, u, s, r, prepared, coarse, plant, p, y, fr, rows, details, b):
    route, role, slack, pick, controls = details
    m = prepared[4]
    post = prepared[-1]
    ix = np.searchsorted(np.flatnonzero(~post), r)
    idx = u[r]
    n = len(r)
    key = z["r"][idx]
    victim = b["v"][ix]
    lag = b["lag"][ix]
    active = victim < 10
    code = np.where(active, victim * 3 + np.searchsorted([31, 63, 192], lag), 30)
    live = b["live"][ix]
    q = forecast(s, "cross", z, u, post, b, ix)
    wrong = q[np.arange(n)[:, None], rotate(live)] * live[:, :, None]
    np.testing.assert_allclose(wrong.sum(1), q.sum(1))
    laws = dict(convoy=q, wrong=wrong, invert=q[:, :, ::-1], blank=forecast(s, "blank", z, u, post, b, ix))

    def flat(a):
        return np.c_[a.reshape(n, -1), 1 - a.sum((1, 2))]

    laws = {k: flat(v) for k, v in laws.items()}
    count = m["count"][r]
    ctx = np.c_[np.ones(n), count[:, 0] - count[:, 1], count == 1]
    side = np.eye(2)[np.arange(30) // 15]
    time = np.eye(3)[np.arange(30) % 3]
    generic = np.concatenate(
        [
            (ctx[:, None, :, None] * side[None, :, None, :]).reshape(n, 30, -1),
            np.broadcast_to((time[:, :, None] * side[:, None]).reshape(1, 30, -1), (n, 30, 6)),
        ],
        2,
    )
    generic = np.pad(generic, ((0, 0), (0, 1), (0, 0)))
    role = np.pad(role.reshape(n, 30, -1), ((0, 0), (0, 1), (0, 0)))
    named = np.concatenate([generic, role], 2)
    base = np.c_[m["material"][r], m["aim"][r, :7], m["access"][r, :27], coarse[r]]
    outputs = {}
    clocks = fr.iloc[r]
    for task, target in [("win", y[r]), ("plant", plant[r].astype(float))]:
        estimates = {k: np.full(n, np.nan) for k in ["base", "routes", "direct", "hold", *controls, *laws]}
        for train, test in zip(*z[s], strict=True):
            t = train[idx]
            v = test[idx]
            a = intercept(scale(base, t))
            x = np.c_[a, scale(route, t)]

            def scenarios(feats, paths, t=t, v=v, target=target):
                hit = paths[np.flatnonzero(t), code[t]]
                beta = fit(np.c_[feats[t], hit * 3], target[t], 240)
                return expit((feats[v] @ beta[: feats.shape[1]])[:, None] + 3 * paths[v] @ beta[feats.shape[1] :])

            def price(values, k="convoy", v=v):
                return (values * laws[k][v]).sum(1)

            basic = scenarios(a, generic)
            cost = scenarios(x, generic)
            name = scenarios(x, named)
            estimates["base"][v] = price(basic)
            estimates["routes"][v] = price(cost)
            estimates["direct"][v] = expit(x[v] @ fit(x[t], target[t], 240))
            estimates["hold"][v] = expit(a[v] @ fit(a[t], target[t], 240))
            for k, alt in controls.items():
                estimates[k][v] = price(scenarios(np.c_[a, scale(alt, t)], generic))
            for k in laws:
                estimates[k][v] = price(name, k) if task == "plant" else price(name - basic, k) + price(basic)
        if task == "win":
            anchor = p["sequence"][r]
            estimates = {
                k: (anchor + 0.5 * (val - estimates["hold" if k in ("direct", "hold") else "base"])).clip(0, 1)
                for k, val in estimates.items()
            }
        outputs[task] = estimates
        start = np.zeros(n, bool)
        start[np.unique(key, return_index=True)[1]] = True
        for tag, k in dict(
            all=np.ones(n, bool), initial=start, later=~start, late=slack.max(1) < 10, escort=count[:, 0] > 1
        ).items():
            if s != "strict" and tag not in ("all", "initial"):
                continue
            for name, ref in [("convoy", key) for key in ["base", "wrong", "routes", "invert", "blank", "direct"]] + [
                ("routes", "base"),
                ("direct", "hold"),
                ("routes", "static"),
                ("routes", "flip"),
            ]:
                report(rows, s, task + "_" + tag, k, name, ref, estimates, target, clocks)
                if tag == "all":
                    rounds(rows, s, k, task + "_round", estimates, name, ref, target, clocks, key)
                    if name == "convoy" and ref == "base":
                        print(rows[-1], flush=True)
    if s == "strict":
        win = outputs["win"]
        for sign in (1, -1):
            j = np.argmax(sign * (win["convoy"] - win["base"]) * (y[r] - 0.5))
            print(
                clocks.iloc[j][["series", "demo", "round"]].to_dict(),
                z["tick"][idx[j]],
                "carrier",
                pick[j],
                "victim",
                victim[j],
                lag[j],
                slack[j],
                "risk",
                q[j, pick[j]],
                "plant",
                outputs["plant"]["convoy"][j],
                plant[r[j]],
                "win",
                win["base"][j],
                win["convoy"][j],
                y[r[j]],
                flush=True,
            )
    for name in ["convoy", "direct"]:
        p[name] = p["sequence"].copy()
        p[name][r] = outputs["win"][name]
        rounds(rows, s, np.ones(len(y), bool), "entire", p, name, "sequence", y, fr, z["r"][u])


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
    cover = lanescores(z, u, data)["screen"]
    stage, _, _ = labels(z, u)
    g = load("lazulitebank-labels", u[~post])
    np.testing.assert_array_equal(g["win_t"], y[~post])
    b = load("cassiteriteflow-events", u[~post])
    truth = np.zeros((len(u), 2, 6))
    truth[~post] = stages(np.concatenate([g["y"][..., :1], b["y"]], axis=2).astype(float))
    assert truth.min() == 0 and truth.max() == 1
    np.testing.assert_array_equal(truth[~post].sum((1, 2)), g["a"] < 10)
    np.testing.assert_array_equal(truth[~post, :, 1].sum(1), (g["a"] == b["who"]) & (g["a"] < 10))
    np.testing.assert_array_equal(truth[~post, 0].sum(1), g["a"] < 5)
    np.testing.assert_array_equal(
        truth[~post, :, 3].sum(1), (b["gone"] == g["a"]) & (b["who"] < 10) & (b["who"] == g["reply"])
    )
    print("counts", truth.sum((0, 1)), flush=True)
    rows = []
    r = eligible(z, u, data, post)
    details = transit(z, u, data, r)
    bank = load("apatitebank-labels", u[~post])
    for s in SPLIT:
        p, ref, law = run(z, d, u, s, prepared, paths, plant, other, coarse, cover, stage, g, truth)
        if s == "strict":
            assert abs(((p["net_mix"][first] - y[first]) ** 2).mean() - 0.179584932) < 1e-8
        test(z, u, s, r, prepared, coarse, plant, p, y, fr, rows, details, bank)
    pd.DataFrame(rows).to_csv(OUT / "cobaltitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
