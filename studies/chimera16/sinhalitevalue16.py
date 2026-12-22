"""Sinhalite. Why do nearest-enemy gaps help after the gun kill?

Predict T victory 32 ticks after a gun death on the unique Iolite
quiet-pair clocks. Development, spectator only. Primary first eligible
per round: Pocket vs reproduced Danburite Coarse on strict folds.
Retain Pressure for already planted rounds. All models share the
Kornerupine postplant price, given current preplant inputs. Only the
odds of a plant and of a T win conditional on no plant are refit
using extra positions. Compare law of three competing outcomes on
unplanted clocks, scored by summed Brier, and the corresponding
individual predictions. All layers fit only legal training demos.

Coarse adds distance summaries with HP and C4 assignment. Holder
was observed at the kill and must still be alive. Pair retains only
the maximum proximity. Spread drops HP and C4 interactions. Shuffle
rotates proximity for HP and C4 assignment within living teammates.
Arrival and Terminal introduce Coarse in just one of the two heads.
Lag uses positions at the gun death with the same current survivors.

Pocket adds separation of the least exposed survivor and whether a
teammate could cover each player's nearest enemy. Compare Last with
only the separation terms and Help with only the latter. Wrong uses
the same helper positions but directs their coverage estimate at the
next live rival in slot order. Static uses helper distance and clear
sightlines without current facing and readiness. None of these proxies
establish that a player spotted or intended to engage an opponent.
After the primary fit, compare arrival refinements with terminal
pricing unchanged. Slim pools peak and average proximity. Mesh
replaces straight-line distances with symmetric nav distances (straight
fallback for failed snaps). Tangled counts how many distinct cross-side
contacts are geometrically feasible without reusing the same player:
greedily match closest players within 1100 units. Pile omits the one-to-one
matching and counts edges. Pairs do not imply visibility or intent.
Place compares proximity of all surviving teammates with each other
instead. Omit excludes one map from the first-read evaluation after scoring.
Opening bins use the closest opposing pair as measured at
decision time. Positive gain reduces squared error.
A terminal T win means T winning without ever planting. Series
intervals condition on fits. Transfer panels overlap, future events
only define targets and retrospective strata.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from danburitevalue16 import (
    OUT,
    RAYS,
    SPLIT,
    danger,
    development,
    expit,
    features,
    fit,
    intercept,
    lanes,
    logistic,
    prepare,
    probe,
    report,
    rotate,
    saved,
    scale,
    stats,
    targets,
    update,
)
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra


def layout(z, u, data):
    now, _, live, c4, *_ = data
    n = len(now)
    row = np.arange(n)[:, None]
    slot = np.arange(10)
    me = slot[:, None] // 5
    enemy = me != slot // 5
    ally = (~enemy) & (slot[:, None] != slot)
    count = live.reshape(n, 2, 5).sum(2)
    body = now[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * now[:, :, 11]
    eye = body.copy()
    eye[:, :, 2] += 19 - 4 * now[:, :, 11]
    delta = body[:, None] - eye[:, :, None]
    dist = np.linalg.norm(delta, axis=3)
    gap = np.where(enemy & live[:, None], dist, 9000)
    rival = np.argmin(gap, axis=2)
    nearest = gap.min(2)
    near = np.exp(-nearest / 550) * live
    hp = now[:, :, 5] / 100
    gear = now[:, :, 7] / 4500
    with np.load(RAYS) as f:
        light, smoke, _ = np.moveaxis(f["rays"][u, :, :, :, 0, :].astype(float), -1, 0)
    x = light * (1 - smoke)
    x[:, 1] = x[:, 1].swapaxes(1, 2).copy()
    ray = x[row, z["order"][u, ::5] // 5]
    current = np.zeros_like(dist)
    current[:, :5, 5:] = ray[:, 0]
    current[:, 5:, :5] = ray[:, 1]
    yaw, pitch = np.deg2rad(now[:, :, 3:5]).transpose(2, 0, 1)
    face = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    angle = (delta * face[:, :, None]).sum(3) / dist.clip(1)
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0) & (now[:, :, 14] <= 0)
    sight = current * (0.25 + 0.75 * ready[:, :, None]) * (0.2 + 0.8 * angle.clip(0) ** 4)

    def side(x):
        return (x * live).reshape(n, 2, 5).sum(2)

    def avg(x):
        return side(x) / count

    def peak(x):
        return (x * live).reshape(n, 2, 5).max(2)

    reroute = rotate(live)
    old = danger(z, u, data)
    coarse = old["coarse"]
    np.testing.assert_allclose(near.max(1), coarse[:, 4])
    spread = np.delete(coarse, [5, 6, 9], axis=1)
    shuffle = coarse.copy()
    shuffle[:, 5:7] = avg(near[row, reroute] * hp)
    shuffle[:, 9] = (near[row, reroute] * c4).sum(1)
    alone = np.where(ally & live[:, None], dist, 9000).min(2)
    fallback = 1 - np.exp(-nearest / 1400)
    away = peak(fallback)
    last = np.c_[
        away,
        away * (count == 1),
        avg(fallback),
        avg(fallback * gear),
        avg(fallback * (alone > 850)),
        side(nearest > 1100),
        peak((nearest < 450) * np.exp(-alone / 600)),
    ]

    def help_terms(focus, light):
        # Candidate player i, teammate k, opponent j = focus[i].
        ring = np.arange(n)[:, None, None]
        k = slot[None, None, :]
        v = focus[:, :, None]
        eligible = ally & live[:, None]
        range_to = np.exp(-dist[ring, k, v] / 850)
        cover = np.where(eligible, range_to * (0.15 + 0.85 * light[ring, k, v]), 0).max(2)
        unprotected = near * (1 - cover)
        return np.c_[
            avg(cover), peak(unprotected), avg(unprotected * hp), avg(unprotected * gear), (unprotected * c4).sum(1)
        ]

    real = help_terms(rival, sight)
    wrong = help_terms(reroute[row, rival], sight)
    static = help_terms(rival, current)
    blocks = dict(
        coarse=coarse,
        pair=coarse[:, 4:5],
        spread=spread,
        shuffle=shuffle,
        lag=old["lag"],
        last=np.c_[coarse, last],
        help=np.c_[coarse, real],
        pocket=np.c_[coarse, last, real],
        wrong=np.c_[coarse, last, wrong],
        static=np.c_[coarse, last, static],
    )
    path = dist.copy()
    for m, ix in z["frame"].iloc[u].groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy" / "navs" / f"de_{m}.json")
        err, node = tree.query(now[ix, :, :3])
        costs = dijkstra(adj, directed=False).astype("f")
        reach = costs[node[:, :, None], node[:, None]]
        valid = (err[:, :, None] < 180) & (err[:, None, :] < 180) & np.isfinite(reach)
        path[ix] = np.where(valid, np.maximum(dist[ix], reach), dist[ix])
        del costs

    def thin(metric, mask):
        minimum = np.where(mask & live[:, None], metric, 9000).min(2)
        prob = np.exp(-minimum / 550) * live
        return np.c_[prob.max(1), avg(prob)]

    slim = thin(dist, enemy)
    both = live[:, :5, None] & live[:, None, 5:]
    edge = np.minimum(dist[:, :5, 5:], dist[:, 5:, :5].swapaxes(1, 2))
    edges = (np.exp(-edge / 550) * both).reshape(n, 25)
    chosen = np.zeros((n, 5), "f")
    occupied = np.zeros((n, 10), bool)
    for k in range(5):
        available = (~occupied[:, :5, None] & ~occupied[:, None, 5:]).reshape(n, 25)
        allowed = edges * available
        best = allowed.argmax(1)
        chosen[:, k] = allowed.max(1)
        occupied[np.arange(n), best // 5] = True
        occupied[np.arange(n), 5 + best % 5] = True

    def measure(x):
        return np.c_[x.max(1), x.sum(1), (x >= np.exp(-2)).sum(1)]

    special = dict(
        slim=slim, mesh=thin(path, enemy), place=thin(dist, ally), tangled=measure(chosen), pile=measure(edges)
    )
    return blocks, near, nearest, special


def run(z, d, u, s, prepared, paths, plant, other, blocks, special):
    reg, here, _, _, p, post = prepared
    r = z["r"][u]
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()
    y = d.win.to_numpy(float)
    target = y[r]
    current = p["aim"][:, :7]
    base = np.c_[p["material"], p["access"], p["dynamic"][:, 7:], current, current * p["first"][:, None]]
    variants = list(blocks) if s == "strict" else ["coarse", "spread", "last", "pocket", "pair"]
    keys = ["pressure", "anchor", "arrival", "terminal", *variants, *special]
    out = {k: np.full(len(r), np.nan) for k in keys}
    race = {k: np.full((len(r), 3), np.nan) for k in keys if k != "pressure"}
    null = np.zeros(len(r))
    for train, test in zip(*z[s], strict=True):
        fitset, held = train[u], test[u]
        legal = np.isin(demos, np.unique(demos[r[fitset]]))
        assert not legal[r[held]].any()
        prior = update(reg, here, legal, y, 100)
        x = intercept(scale(base, fitset))
        direct = logistic(x, fitset, held, target, 300, prior)
        for a in out.values():
            a[held] = direct
        t = fitset & ~post
        v = held & ~post
        yes = t & plant
        no = t & ~plant
        raw = intercept(scale(np.c_[base, paths[:, 0], paths[:, 1]], t))
        alternate = logistic(raw, yes, v, other, 100, null)
        gap = paths[:, 0] - paths[:, 1]
        gap = (gap / gap[yes].std(0).clip(0.05)).clip(-5, 5)
        priced = np.c_[raw[yes], gap[yes] * (1.0 - 2.0 * other[yes, None])]
        beta = fit(priced, target[yes], 300, prior[yes])
        a = prior[v] + raw[v] @ beta[: raw.shape[1]]
        b = gap[v] @ beta[raw.shape[1] :]
        converted = expit(a + b) * (1 - alternate) + expit(a - b) * alternate
        x = intercept(scale(base, t))
        pb = logistic(x, t, v, plant, 125, null)
        nb = logistic(x, no, v, target, 300, prior)
        pairs = dict(anchor=(pb, nb))
        for key in variants:
            q = np.c_[x, scale(blocks[key], t)]
            pairs[key] = (logistic(q, t, v, plant, 125, null), logistic(q, no, v, target, 300, prior))
        for key, block in special.items():
            q = np.c_[x, scale(block, t)]
            pairs[key] = (logistic(q, t, v, plant, 125, null), nb)
        pairs["arrival"] = (pairs["coarse"][0], nb)
        pairs["terminal"] = (pb, pairs["coarse"][1])
        for key, (prob, terminal) in pairs.items():
            race[key][v] = np.c_[prob, (1 - prob) * terminal, (1 - prob) * (1 - terminal)]
            out[key][v] = prob * converted + (1 - prob) * terminal
    assert np.isfinite(list(out.values())).all()
    for a in race.values():
        np.testing.assert_allclose(a[~post].sum(1), 1)
    return out, race


def main():
    z = saved()
    d, h = development()[:2]
    _, u = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    assert len(u) == 9020
    prepared = prepare(z, d, h, u)
    fr = z["frame"].iloc[u]
    y = fr.win.to_numpy(float)
    first = prepared[4]["first"]
    lag = z["dead"][u].min(1)
    post = prepared[-1]
    data = probe(z, u, post)
    paths = lanes(data, features(data))["live"]
    plant, other, delay = targets(z, u, data, post, d)
    blocks, near, nearest, special = layout(z, u, data)
    truth = np.c_[plant, ~plant & (y == 1), ~plant & (y == 0)]
    groups = dict(
        first=first,
        all=np.ones(len(u), bool),
        clear32=first & (lag > 32),
        nine=first & (prepared[4]["count"].sum(1) == 9),
        thin=~post & (prepared[4]["count"].min(1) == 1),
    )
    rows = []
    for s in SPLIT:
        p, law = run(z, d, u, s, prepared, paths, plant, other, blocks, special)
        print(s, {k: round(float(((b[first] - y[first]) ** 2).mean()), 7) for k, b in p.items()}, flush=True)
        for tag, sel in groups.items():
            if s != "strict" and tag not in ("first", "all", "clear32"):
                continue
            tests = [
                ("pocket", "coarse"),
                ("pocket", "last"),
                ("last", "coarse"),
                ("coarse", "anchor"),
                ("coarse", "pressure"),
                ("coarse", "pair"),
                ("coarse", "spread"),
                ("arrival", "anchor"),
                ("terminal", "anchor"),
            ]
            if s == "strict":
                tests.extend(
                    [
                        ("pocket", "wrong"),
                        ("pocket", "static"),
                        ("pocket", "help"),
                        ("coarse", "shuffle"),
                        ("coarse", "lag"),
                    ]
                )
            tests.extend(
                [
                    ("arrival", "coarse"),
                    ("arrival", "pressure"),
                    ("slim", "arrival"),
                    ("slim", "anchor"),
                    ("slim", "pressure"),
                    ("slim", "place"),
                    ("mesh", "slim"),
                    ("tangled", "slim"),
                    ("tangled", "pile"),
                ]
            )
            for model, ref in tests:
                report(rows, s, tag, sel, model, ref, p, y, fr)
            if tag in ("first", "all"):
                for model, ref in [
                    ("coarse", "anchor"),
                    ("pocket", "coarse"),
                    ("last", "coarse"),
                    ("coarse", "pair"),
                    ("arrival", "anchor"),
                    ("slim", "anchor"),
                    ("tangled", "slim"),
                ]:
                    k = sel & ~post
                    l1 = ((law[model][k] - truth[k]) ** 2).sum(1)
                    l0 = ((law[ref][k] - truth[k]) ** 2).sum(1)
                    rows.append(
                        dict(
                            scope="race_" + tag,
                            n=k.sum(),
                            split=s,
                            model=model,
                            ref=ref,
                            score=l1.mean(),
                            base=l0.mean(),
                            gain=(l0 - l1).mean(),
                            **stats(fr[k], l0 - l1),
                        )
                    )
                    for j, task in enumerate(["plant", "sweep", "denial"]):
                        fc = {key: a[:, j] for key, a in law.items()}
                        report(rows, s, task + "_" + tag, k, model, ref, fc, truth[:, j], fr)
        if s == "strict":
            assert abs(((y[first] - p["coarse"][first]) ** 2).mean() - 0.180128098) < 1.0e-8
            for arena in sorted(fr["map"].unique()):
                for k in ["arrival", "slim"]:
                    report(rows, s, "omit_" + arena, first & (fr["map"].to_numpy() != arena), k, "anchor", p, y, fr)
            for lo, hi in [(0, 400), (400, 800), (800, 9000)]:
                k = first & ~post & (near.max(1) <= np.exp(-lo / 550)) & (near.max(1) > np.exp(-hi / 550))
                report(rows, s, "gap" + str(lo), k, "arrival", "anchor", p, y, fr)
                report(
                    rows,
                    s,
                    "plant_gap" + str(lo),
                    k,
                    "arrival",
                    "anchor",
                    {name: a[:, 0] for name, a in law.items()},
                    plant,
                    fr,
                )
            for model, ref in [("arrival", "anchor"), ("pocket", "coarse")]:
                i = np.argmax(np.where(first & ~post & (lag > 32), abs(p[model] - p[ref]), -1))
                print(
                    fr.iloc[i][["series", "demo", "round"]].to_dict(),
                    z["tick"][u[i]],
                    lag[i],
                    y[i],
                    delay[i],
                    data[0][i, :, 5],
                    np.round(nearest[i]),
                    {
                        j: round(float(p[j][i]), 3)
                        for j in ["anchor", "arrival", "coarse", "last", "pocket", "slim", "tangled"]
                    },
                    np.round(law[ref][i], 3),
                    np.round(law[model][i], 3),
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "sinhalitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
