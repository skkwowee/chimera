"""Titanite. Could a T retrieve C4, carry it past defenders and still plant?

Development-only spectator forecasts at Zunyite loose C4 reads. The
primary test adds Passage to Zunyite Direct with equal weight per round.
Reproduce its within-fold change in win probability with and without
drop location and transfer half the difference to Sequence. Refit with
the same regularization and extra time-to-reach terms. Fit plant chance
separately. No held estimates enter training. Intervals resample whole
series conditional on fits. Panels overlap.

Use the release body location as the estimated C4 location, then compute
one shortest directed path from there to each radar site. At five
checkpoints estimate whether CTs could arrive before the fastest T
returning with C4 and whether other Ts can get there to meet them. Use
225 units/s and a nominal 3.2 seconds to plant. Small timing offsets for
motion use only the prior half second. The motion adjusts player approach
times, not route length. This is a geometric test, not a path prediction
or evidence of intent, awareness, actual obstruction or inevitable
timeout. The radar masks are approximate, especially on stacked levels.
Use straight distance for off-mesh and disconnected endpoints.

Clock keeps only deadline and fastest travel. Terminal drops interior
checkpoint tests. Static ignores approach velocities in these new fields.
Wrong swaps only the destination-specific CT access between the two
paths. Straight replaces route times to checkpoints and the second leg
with Euclidean distances. Limited uses estimated slack below five seconds, not actual outcome.

Exploratory after the primary test revealed no observed plant with both
slacks negative. Deadline tests a binary plant veto, with a corresponding
Direct win adjustment estimated from a training-only conditional model:
subtract the projected plant incidence times the fitted spread between
plant and no plant, clipped to [0,1]. A no-plant win remains possible.
Control vetoes: Air uses direct distances, Soft accepts half of Deadline's
odds change, Time uses remaining time alone below ten seconds. Follow-up
panels reuse the data that suggested the veto. No statistical confirmation.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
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
    locations,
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


def paths_to_sites(z, u, data, extras):
    r, *_ = extras
    us = u[r]
    keys = list(zip(z["r"][us], z["tick"][us] - 32, z["initiator"][us], z["fallen"][us], strict=True))
    with np.load(OUT / "gentianvalue-grid-local.npz") as f:
        index = {tuple(v): i for i, v in enumerate(f["kills"])}
        home = f["home"][[index[a] for a in keys]]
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
    raw = np.linalg.norm(path - home[:, None, None], axis=3)
    progress = (np.linalg.norm(path[:, :, :, None] - old[:, None, None, :, :3], axis=4) - line).clip(-125, 125)
    print("routed both sites", good.all(1).sum(), flush=True)
    return x, live, steps, dist, progress, line, raw, good


def terms(geo, left):
    x, live, steps, dist, progress, line, raw, _ = geo
    n = len(x)
    hp = x[:, :, 5] / 100
    armed = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    power = (0.6 + 0.4 * hp) * (0.6 + 0.4 * armed)

    def design(distance=dist, leg=steps, motion=True, wrong=False):
        eta = np.maximum(0, distance - (progress * 0.75 if motion else 0)) / 225.0
        eta = np.where(live[:, None, None], eta, 100.0)
        if wrong:
            eta[:, :, :, 5:] = eta[:, ::-1, :, 5:].copy()
        pick = eta[:, 0, 0, :5].argmin(1)
        cost = eta[:, 0, 0, :5].min(1)
        walk = cost[:, None, None] + leg / 225
        slack = left[:, None] - walk[:, :, 4] - 3.2
        reach = expit(slack / 2)
        key = np.arange(n)
        pressure = expit((walk[:, :, :, None] + 0.3 - eta) / 1.2) * power[:, None, None]
        ct = pressure[:, :, :, 5:]
        escort = pressure[:, :, :, :5].copy()
        escort[key, :, :, pick] = 0
        deny = ct.max(3) / (1 + escort.sum(3))
        contested = ct.sum(3) - escort.sum(3)
        # Potential lone front, uncovered and outnumbered.
        net = np.tanh(contested / 1.5)
        chance = reach * (1 - 0.75 * deny.max(2))
        clean = reach * (1 - 0.75 * deny[:, :, 4])
        path = reach * expit(-net.max(2) * 2)
        basic = np.c_[
            np.tanh(slack.max(1) / 10),
            reach.min(1),
            reach.max(1),
            np.tanh(cost / 5),
            np.tanh(walk[:, :, 4].min(1) / 10),
        ]
        end = np.c_[
            basic,
            clean.max(1),
            net[:, :, 4].min(1),
            deny[:, :, 4].min(1),
            ct[:, :, 4].max(2).min(1),
            escort[:, :, 4].sum(2).max(1),
        ]
        full = np.c_[
            end,
            chance.max(1),
            path.max(1),
            deny.max(2).min(1),
            net.max(2).min(1),
            net.mean(2).min(1),
            deny.mean(2).min(1),
            chance.min(1),
            np.maximum(net[:, :, 0], 0).max(1),
        ]
        return basic, end, full, slack

    clock, terminal, full, slack = design()
    return (
        dict(
            clock=clock,
            terminal=terminal,
            passage=full,
            wrong=design(wrong=True)[2],
            static=design(motion=False)[2],
            straight=design(line, raw)[2],
        ),
        slack,
        design(line, raw)[3],
    )


def test(z, u, s, prepared, coarse, plant, extras, p, y, fr, rows, travel, slack, air, valid):
    r, blocks, controls, picked, died, age, left, wait = extras
    m = prepared[4]
    key = z["r"][u[r]]
    state = np.c_[m["material"][r], m["aim"][r, :7], m["access"][r, 20:27], coarse[r], controls]
    target = plant[r].astype(float)
    win = y[r]
    prob = {k: np.full(len(r), np.nan) for k in ["direct", *travel]}
    future = {k: np.full(len(r), np.nan) for k in prob}
    spread = np.zeros(len(r))
    count = m["count"][r]
    link = np.c_[np.ones(len(r)), count[:, 0] - count[:, 1], count == 1, np.exp(-left / 20)]
    for train, test in zip(*z[s], strict=True):
        t = train[u[r]]
        v = test[u[r]]
        base = intercept(scale(state, t))
        x = np.c_[base, scale(blocks["bridge"], t)]
        zero = expit(base[v] @ fit(base[t], win[t], 220))
        for k in prob:
            a = x if k == "direct" else np.c_[x, scale(travel[k], t)]
            add = expit(a[v] @ fit(a[t], win[t], 220)) - zero
            prob[k][v] = (p["sequence"][r[v]] + 0.5 * add).clip(0, 1)
            future[k][v] = expit(a[v] @ fit(a[t], target[t], 220))
        coefficient = fit(np.c_[x[t], 2 * target[t, None] * link[t]], win[t], 100)
        price = x[v] @ coefficient[: x.shape[1]]
        spread[v] = expit(price + 2 * link[v] @ coefficient[x.shape[1] :]) - expit(price)
    stop = slack.max(1) < 0
    for name, weight in dict(deadline=stop, air=air.max(1) < 0, time=left < 10, soft=0.5 * stop).items():
        future[name] = future["direct"] * (1 - weight.astype(float))
        prob[name] = (prob["direct"] - future["direct"] * weight * spread).clip(0, 1)
    clocks = fr.iloc[r]
    initial = np.zeros(len(r), bool)
    initial[np.unique(key, return_index=True)[1]] = True
    scopes = dict(
        loose=np.ones(len(r), bool),
        initial=initial,
        veto=stop,
        late=left <= 25,
        limited=slack.max(1) < 5,
        death=died,
        both=valid.all(1),
        placed=~died,
        notnuke=clocks["map"].to_numpy() != "nuke",
    )
    prob["sequence"] = p["sequence"][r]
    for tag, k in scopes.items():
        if tag not in ("loose", "initial", "late", "veto", "limited") and s != "strict":
            continue
        contrasts = [("passage", "direct"), ("passage", "sequence"), ("direct", "sequence"), ("deadline", "direct")]
        if tag == "loose":
            contrasts.extend(("deadline", name) for name in ["air", "time", "soft"])
            contrasts.extend(("passage", name) for name in travel if name != "passage")
            contrasts.extend((name, "direct") for name in travel if name != "passage")
        for name, base in contrasts:
            report(rows, s, tag, k, name, base, prob, win, clocks)
            if tag == "loose":
                rounds(rows, s, k, "round", prob, name, base, win, clocks, key)
                if base == "direct" and name == "passage":
                    print(rows[-1], flush=True)
            if base != "sequence":
                report(rows, s, "plant_" + tag, k, name, base, future, target, clocks)
    if s == "strict":
        for sign in [1, -1]:
            j = np.argmax((prob["passage"] - prob["direct"]) * (win - 0.5) * sign)
            print(
                clocks.iloc[j][["series", "demo", "round"]].to_dict(),
                z["tick"][u[r[j]]],
                age[j],
                died[j],
                left[j],
                slack[j],
                wait[j],
                future["direct"][j],
                future["passage"][j],
                target[j],
                prob["sequence"][j],
                prob["direct"][j],
                prob["passage"][j],
                win[j],
                flush=True,
            )
        for flag in [0, 1]:
            mask = stop & (win == flag)
            if mask.any():
                j = np.argmax(mask * abs(prob["direct"] - prob["deadline"]))
                print(
                    "deadline",
                    clocks.iloc[j][["series", "demo", "round"]].to_dict(),
                    z["tick"][u[r[j]]],
                    age[j],
                    left[j],
                    slack[j],
                    wait[j],
                    future["direct"][j],
                    target[j],
                    prob["direct"][j],
                    prob["deadline"][j],
                    win[j],
                    flush=True,
                )
    for k in ["direct", "passage", "deadline"]:
        p[k] = p["sequence"].copy()
        p[k][r] = prob[k]
    for tag, k in dict(all=np.ones(len(y), bool), first=m["first"], later=~m["first"]).items():
        report(rows, s, tag, k, "passage", "sequence", p, y, fr)
        if tag != "first":
            rounds(rows, s, k, tag + "_round", p, "passage", "sequence", y, fr, z["r"][u])
            rounds(rows, s, k, tag + "_round", p, "deadline", "direct", y, fr, z["r"][u])
    return prob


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
    extras = locations(z, u, data, post)
    geo = paths_to_sites(z, u, data, extras)
    travel, slack, air = terms(geo, extras[-2])
    print(
        "limited and plant",
        [(int(mask.sum()), int(plant[extras[0]][mask].sum())) for mask in [slack.max(1) < 0, slack.max(1) < 5]],
        flush=True,
    )
    for s in SPLIT:
        p, ref, law = run(z, d, u, s, prepared, paths, plant, other, coarse, cover, stage, g, truth)
        if s == "strict":
            assert abs(((p["net_mix"][first] - y[first]) ** 2).mean() - 0.179584932) < 1e-8
        test(z, u, s, prepared, coarse, plant, extras, p, y, fr, rows, travel, slack, air, geo[-1])
    pd.DataFrame(rows).to_csv(OUT / "titanitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
