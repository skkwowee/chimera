"""Local reinforcement after forecast casualties. Development only."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit, folds, load_forecasts, panel
from worldchain16 import paths
from worldemission16 import signals
from worldinertia16 import OFF, angles, hits
from worldmany16 import outcomes, race
from worldrays16 import rays
from worldsupportgate16 import support
from worldturngate16 import read


def lengths(meta, now):
    xyz = now[:, :, :3]
    direct = np.linalg.norm(xyz[:, :, None] - xyz[:, None, :], axis=3)
    route = direct.copy()
    valid = np.zeros_like(route, dtype=bool)
    for name, ids in meta.groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy" / "navs" / f"de_{name}.json")
        error, cell = tree.query(xyz[ids])
        source, labels = np.unique(cell.ravel(), return_inverse=True)
        labels = labels.reshape(cell.shape)
        for start in range(0, len(source), 128):
            dist = dijkstra(adj, indices=source[start : start + 128])
            a, b = np.where((labels >= start) & (labels < start + 128))
            value = dist[labels[a, b, None] - start, cell[a]]
            ok = (error[a, b, None] < 180) & (error[a] < 180) & np.isfinite(value)
            valid[ids[a], b] = ok
            route[ids[a], b] = np.where(ok, np.maximum(value, direct[ids[a], b]), direct[ids[a], b])
    return direct, route, valid


def local(distance, alive):
    # Rows are the potential helpers, columns are the focal players.
    side = np.arange(10) // 5
    friend = (side[:, None] == side[None, :]) & ~np.eye(10, dtype=bool)
    foe = side[:, None] != side[None, :]
    near = np.exp(-distance / 550) * alive[:, :, None]
    allies = (near * friend).sum(1)
    pressure = (near * foe).sum(1)

    def gap(val):
        grouped = (val * alive).reshape(len(val), 2, 5).sum(2)
        return grouped[:, 0] - grouped[:, 1]

    return np.c_[gap(np.exp(-allies)), gap(np.maximum(pressure - allies, 0)), gap(pressure / (1 + allies))]


def main():
    d, meta, r, g, u, s, v, rev, keep, _, _, x, _, ctx, _, _, _, opener = panel()
    t = core()
    n = len(g)
    ix = np.arange(n)
    old = t["x"][:, -1]
    now = read(d, t, 2)
    keep &= ((old[:, :, 5] > 0) == (now[:, :, 5] > 0)).all(1) & ~now[:, :, 13].any(1)
    mid = read(d, t, 1)
    assert OFF[-3] == -8
    prior = t["x"][:, -3]
    keep &= ~t["miss"][:, -3] & ((old[:, :, 5] > 0) == (mid[:, :, 5] > 0)).all(1)
    hurt = hits(d, r, t, u, s, v)
    dt = outcomes(d, r, t, u, s, v)
    assert (dt[keep[u]] > 16).all()

    def group(p):
        return np.bincount(u, p, minlength=n)

    stamp = np.full(n, 999)
    np.minimum.at(stamp, u, dt)
    first = (dt == stamp[u]) & (dt <= 128)
    first &= group(first)[u] == 1

    y = d.win.to_numpy()[r]
    ctx = np.c_[ctx, now[:, :, 5].reshape(n, 2, 5).sum(2) / 100]
    data = angles(old, now, mid, prior, u, s, v, rev, x, hurt)
    _, wall, _, ready = rays(d, r, t, old, mid, now, u, s, v)

    def add(z, visible):
        return np.c_[z, visible[:, 1:], visible[rev, 2], ready, visible[:, 2] * ready]

    dry = add(data["full"], wall)
    cue, avail = signals(d, t, r)
    keep &= avail
    designs = support(old, now, u, s, v, rev, wall, ready, cue, data["full"][:, -2], dry)
    i, j, role, second = paths(u, s, v, dt, first)
    edge = designs["context"]
    live = (old[:, :, 5] > 0).reshape(n, 2, 5).sum(2)
    assert (live > 0).all()
    left, right = live.T
    # Counts of T and CT victims in paths containing up to two unique kills.
    observed = np.c_[group((first | second) * (v < 5)), group((first | second) * (v >= 5))]
    thin = live.min(1) <= 2
    alive = old[:, :, 5] > 0
    straight, route, ok = lengths(d.iloc[r], now)
    edges = alive[:, :, None] & alive[:, None, :] & ~np.eye(10, dtype=bool)
    print("route coverage", ok[keep][edges[keep]].mean(), flush=True)
    peer = rotate(alive)
    wrong = route[ix[:, None, None], peer[:, :, None], peer[:, None, :]]
    # Unique casualty sets include the empty set and unordered victim pairs.
    sets = np.vstack(
        [
            np.zeros(10, bool),
            np.eye(10, dtype=bool),
            np.eye(10, dtype=bool)[np.triu_indices(10, 1)[0]] | np.eye(10, dtype=bool)[np.triu_indices(10, 1)[1]],
        ]
    )
    lookup = np.zeros((10, 10), int)
    a, b = np.triu_indices(10, 1)
    lookup[a, b] = lookup[b, a] = np.arange(11, len(sets))
    truth1 = group(first * (v + 1)).astype(int)
    truth2 = group(second * (v + 1)).astype(int)
    target = np.where(truth2 > 0, lookup[truth1 - 1, truth2 - 1], truth1)
    count = sets.reshape(len(sets), 2, 5).sum(2)
    np.testing.assert_array_equal(count[target], observed)
    context = np.c_[ctx, left == 1, right == 1, (left - right) / np.sqrt(left + right)]
    tleft = left[:, None] - count[:, 0]
    cleft = right[:, None] - count[:, 1]
    terminal = (cleft == 0).astype(float) - (tleft == 0)
    net = np.broadcast_to(count[:, 1] - count[:, 0], terminal.shape)
    scaled = (tleft - cleft) / np.sqrt((tleft + cleft).clip(min=1)) - (left - right)[:, None] / np.sqrt(left + right)[
        :, None
    ]
    base = np.stack([net, scaled, terminal], 2)
    geometry = {}
    for key, dist in [("route", route), ("straight", straight), ("wrong", wrong)]:
        geometry[key] = np.stack([local(dist, alive & ~dead) for dead in sets], axis=1)
    # Anchor strength to the two bombsites at the observed pose, without future plant labels.
    from inletrole16 import routes
    from scipy.special import softmax

    distance, valid = routes(d.iloc[r], np.stack([old[:, :, :10], now[:, :, :10]], axis=1))
    dist = distance[:, 1]
    print("site nav", valid[keep, 1].mean(), flush=True)
    carrier = old[:, :, 15]

    def site(dead, flip=False):
        weight = np.exp(-dist / 850) * (alive & ~dead)[:, None, :]
        ts = weight[:, :, :5].sum(2)
        cs = weight[:, :, 5:].sum(2)
        if flip:
            cs = cs[:, ::-1]
        c4 = (weight * carrier[:, None, :]).sum(2)
        focus = softmax(3 * c4 + ts, axis=1)
        advantage = (ts - cs) / np.sqrt(1 + ts + cs)
        return np.c_[ts.max(1), cs.min(1), c4.max(1), (focus * advantage).sum(1), advantage.max(1)]

    geometry["site"] = np.stack([site(dead) for dead in sets], axis=1)
    geometry["opposite"] = np.stack([site(dead, True) for dead in sets], axis=1)
    train = first[i]
    h, grp = np.unique(i[train], return_inverse=True)
    rows = []

    ref = pd.read_csv(OUT / "worldlastgate16.csv")
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, len(load_forecasts()[0]), split)
        tr, te = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(te.sum(0), use)
        assert not (tr & te).any()
        use = use & keep
        fold = te.argmax(0)
        w = (tr & keep) / np.bincount(g[keep], minlength=len(meta))[g].clip(min=1)
        p = race(edge, first, u, w, fold)
        coef = np.vstack(
            [fit(edge[j[train]], second[j[train]], grp, w[b : b + 6, u[h]], True, pen=32) for b in range(0, len(w), 6)]
        )
        rate = np.exp((edge * coef[fold[u]]).sum(1))[j]
        stop = p / (1 + np.bincount(i, rate, minlength=len(p)))
        joint = stop[i] * rate
        prob = np.zeros((n, len(sets)))
        prob[:, 0] = 1 - group(p)
        np.add.at(prob, (u, 1 + v), stop)
        np.add.at(prob, (u[i], lookup[v[i], v[j]]), joint)
        np.testing.assert_allclose(prob.sum(1), 1)
        assert not (prob[(tleft < 0) | (cleft < 0)] > 1e-9).any()

        def forecast(extra, prob=prob, w=w, fold=fold, labels=target):
            a = np.c_[context, extra[ix, labels]]
            b = fit(a, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
            raw = (context * b[:, : context.shape[1]]).sum(1)
            pred = expit(raw[:, None] + (extra * b[:, None, context.shape[1] :]).sum(2))
            return (pred * prob).sum(1)

        pred = {"curve": forecast(base)}
        for key, features in geometry.items():
            fixed = np.broadcast_to(features[:, :1], features.shape)
            pred[key] = forecast(np.concatenate([base, fixed, features - fixed], 2))
            pred[key + "_delta"] = forecast(np.concatenate([base, features - fixed], 2))
            if key != "wrong":
                pred[key + "_only"] = forecast(np.concatenate([base, fixed], 2))
        # Direct state and ablations using the same site variables.
        siteblock = geometry["site"]
        fixed = np.broadcast_to(siteblock[:, :1], siteblock.shape)
        change = siteblock - fixed
        pred["direct_site"] = forecast(fixed)
        first_mass = np.zeros_like(prob)
        first_mass[:, 0] = prob[:, 0]
        np.add.at(first_mass, (u, v + 1), p)
        pred["site_first"] = forecast(np.concatenate([base, fixed, change], 2), prob=first_mass, labels=truth1)
        pred["c4"] = forecast(np.concatenate([base, fixed[:, :, 2:3], change[:, :, 2:3]], 2))
        pred["strength"] = forecast(np.concatenate([base, fixed[:, :, :3], change[:, :, :3]], 2))
        pred["zone"] = forecast(np.concatenate([base, fixed[:, :, 3:], change[:, :, 3:]], 2))
        pred["combined"] = forecast(
            np.concatenate([base, fixed, change, geometry["straight"] - geometry["straight"][:, :1]], 2)
        )
        err = {k: ((q - y) ** 2)[:, None] for k, q in pred.items()}
        tests = [("route", k) for k in ["curve", "straight", "wrong", "route_only"]] + [
            ("straight", "curve"),
            ("route_only", "curve"),
            ("straight", "straight_only"),
        ]
        tests.extend(
            [(k, "curve") for k in ["route_delta", "straight_delta", "site", "site_only", "site_delta", "opposite"]]
        )
        tests.extend(
            [
                ("route_delta", "wrong_delta"),
                ("site", "site_only"),
                ("site", "opposite"),
                ("site_delta", "opposite_delta"),
            ]
        )
        tests.extend([("site", k) for k in ["direct_site", "site_first", "c4", "strength", "zone", "combined"]])
        for scope, sel in [("all", use), ("thin", use & thin), ("deep", use & ~thin)]:
            compare(rows, meta, g, sel, 16, scope, split, err, tests, ["win"])
        prior_score = ref.query("split==@split and design=='curve_vs_mask' and scope=='all'")
        cur = pd.DataFrame(rows).query("split==@split and scope=='all' and design=='route_vs_curve'")
        np.testing.assert_allclose(prior_score.one, cur.two, atol=1e-8)
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldlocalgate16.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
